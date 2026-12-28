"""Local API, SSE streaming, and request/queue monitoring."""
from contextlib import asynccontextmanager
import asyncio,json,os,subprocess,time
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from pydantic import BaseModel,Field,ConfigDict
from runtime import MODEL_ID
from supervisor import SupervisedRuntime
from scheduler import Scheduler,Overloaded,InvalidRequest

async def gpu_sampler(app):
    def sample():
        result=subprocess.run(["nvidia-smi","--query-gpu=memory.used,memory.total,utilization.gpu","--format=csv,noheader,nounits"],
            capture_output=True,text=True,timeout=3,check=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        used,total,util=map(int,result.stdout.strip().splitlines()[0].split(","))
        return {"used_mib":used,"total_mib":total,"util_pct":util,"sampled_at":time.time()}
    while True:
        try:
            app.state.gpu=await asyncio.to_thread(sample)
            app.state.engine.set_gpu_memory(app.state.gpu['used_mib'],app.state.gpu['total_mib'])
        except Exception:app.state.gpu=None
        await asyncio.sleep(3)

class Generate(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    prompt:str=Field(min_length=1,max_length=6000)
    max_tokens:int=Field(default=64,ge=1,le=128)
    seed:int=Field(default=42,ge=0,lt=2**31)
    cache:bool=False
    timeout:float=Field(default=15,ge=.1,le=60)
    stream:bool=True

def create_app(runtime_factory=SupervisedRuntime,slots=2,concurrency=1,queue_limit=16,policy="shortest",deduplicate=True):
    if not 1<=concurrency<=slots<=2:raise ValueError("Concurrency must not exceed backend slots")
    @asynccontextmanager
    async def lifespan(app):
        runtime=runtime_factory(slots=slots)
        await runtime.start()
        app.state.backend=runtime
        app.state.engine=Scheduler(runtime,concurrency=concurrency,queue_limit=queue_limit,context=1024,policy=policy,deduplicate=deduplicate)
        app.state.tokenizer=asyncio.Semaphore(4)
        app.state.gpu=None
        monitor=asyncio.create_task(gpu_sampler(app))
        try:yield
        finally:
            monitor.cancel()
            await asyncio.gather(monitor,return_exceptions=True)
            await app.state.engine.close()
            await runtime.close()
    app=FastAPI(title="Local LLM Serving Engine",lifespan=lifespan)
    @app.get("/",response_class=HTMLResponse)
    async def index():return Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    @app.get("/health")
    async def health():
        if hasattr(app.state.backend,"ready") and not app.state.backend.ready():
            raise HTTPException(503,"Inference backend unavailable")
        return {"status":"ok","model":MODEL_ID}
    @app.get("/metrics")
    async def metrics():return {**app.state.engine.metrics(),"gpu":app.state.gpu,"runtime":app.state.backend.metrics() if hasattr(app.state.backend,"metrics") else {"state":"ready"}}
    @app.get("/benchmark")
    async def benchmark_report():
        path=Path(__file__).with_name("BENCHMARK_SUMMARY.json")
        if not path.exists():return {"available":False}
        return json.loads(path.read_text(encoding="utf-8"))
    @app.get("/advanced")
    async def advanced_report():
        path=Path(__file__).with_name("ADVANCED_SUMMARY.json")
        if not path.exists():return {"available":False}
        return json.loads(path.read_text(encoding="utf-8"))
    @app.post("/generate")
    async def generate(g:Generate,r:Request):
        engine=app.state.engine
        if hasattr(app.state.backend,"ready") and not app.state.backend.ready():
            raise HTTPException(503,"Inference backend restoring; retry later")
        if app.state.tokenizer.locked():
            engine.counts["rejected"]+=1;raise HTTPException(429,"Admission busy; retry later")
        try:
            async with app.state.tokenizer:
                n=await asyncio.wait_for(app.state.backend.tokenize(g.prompt),3)
            j=engine.submit(g.prompt,n,g.max_tokens,g.seed,g.cache,g.timeout)
        except InvalidRequest as e:raise HTTPException(422,str(e)) from None
        except Overloaded as e:raise HTTPException(429,str(e)) from None
        except Exception:raise HTTPException(503,"Tokenizer unavailable") from None
        if not g.stream:
            try:
                while j.outcome is None:
                    if await r.is_disconnected():engine.cancel(j);raise HTTPException(499,"Client disconnected")
                    await asyncio.sleep(.03)
                return j.outcome
            finally:
                if j.outcome is None:engine.cancel(j)
        async def events():
            try:
                while True:
                    event=await j.events.get()
                    yield "data: "+json.dumps(event,ensure_ascii=False)+"\n\n"
                    if event["type"]=="done":break
            finally:
                if j.outcome is None:engine.cancel(j)
        return StreamingResponse(events(),media_type="text/event-stream",headers={"Cache-Control":"no-cache"})
    return app

app=create_app(slots=int(os.getenv("LLM_SLOTS","2")),concurrency=int(os.getenv("LLM_CONCURRENCY","2")),
               queue_limit=int(os.getenv("LLM_QUEUE_LIMIT","16")),policy=os.getenv("LLM_POLICY","adaptive"),deduplicate=os.getenv("LLM_DEDUPLICATE","1")!="0")

