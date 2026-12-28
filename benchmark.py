"""Controlled local benchmark; never uses paid model APIs."""
from __future__ import annotations
import asyncio, json, math, os, statistics, time, platform, subprocess, argparse
from pathlib import Path
from runtime import LocalRuntime,MODEL_SHA,MODEL_ID
from scheduler import Scheduler
from datetime import datetime,timezone

def percentile(vals,p):
    return sorted(vals)[max(0,math.ceil(len(vals)*p)-1)] if vals else None
def summary(rows,wall):
    success=[r for r in rows if r["status"]=="ok"]
    tokens=sum(r["output_tokens"] for r in success)
    generated=sum(r["output_tokens"] for r in success if not r.get("cache_hit"))
    return {"requests":len(rows),"success":len(success),"failed":len(rows)-len(success),
            "wall_s":wall,"requests_per_s":len(success)/wall,
            "delivered_tokens_per_s":tokens/wall,"generated_tokens_per_s":generated/wall,
            "tokens_delivered":tokens,"tokens_generated":generated,
            "p50_latency_s":percentile([r["latency_s"] for r in success],.5),
            "p95_latency_s":percentile([r["latency_s"] for r in success],.95),
            "p95_ttft_s":percentile([r["ttft_s"] for r in success if r["ttft_s"] is not None],.95),
            "cache_hits":sum(bool(r.get("cache_hit")) for r in success)}
def gpu_memory():
    try:
        return subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,memory.total","--format=csv,noheader"],
            text=True,timeout=5).strip()
    except Exception:return "unavailable"

async def direct(backend,prompt,max_tokens,seed):
    start=time.monotonic();first=None;pieces=[];n=None
    try:
        async for event in backend.stream(prompt,max_tokens,seed):
            if event.text:
                if first is None:first=time.monotonic()
                pieces.append(event.text)
            if event.done:n=event.tokens
        if n is None:raise RuntimeError("Missing output count")
        return {"status":"ok","latency_s":time.monotonic()-start,"ttft_s":None if first is None else first-start,
                "output_tokens":n,"cache_hit":False,"text":"".join(pieces)}
    except Exception:return {"status":"backend_error","latency_s":time.monotonic()-start,"ttft_s":None,"output_tokens":0,"cache_hit":False,"text":""}
async def run_batch(backend,workload,mode,*,concurrency=1,cache=False):
    # Tokenize outside measured interval for every policy; baseline and scheduler
    # see identical model and inputs. No claim of end-to-end HTTP overhead.
    counts=[await backend.tokenize(p) for p,_,_ in workload]
    scheduler=None if mode=="direct" else Scheduler(backend,concurrency=concurrency,
        queue_limit=32,policy=mode,context=1024)
    start=time.monotonic()
    try:
        if scheduler is None:
            rows=await asyncio.gather(*(direct(backend,*w) for w in workload))
        else:
            jobs=[scheduler.submit(p,n,t,s,cache=cache,timeout=60) for (p,t,s),n in zip(workload,counts)]
            rows=await asyncio.gather(*(scheduler.result(j) for j in jobs))
        return summary(rows,time.monotonic()-start),rows
    finally:
        if scheduler:await scheduler.close()

async def benchmark(repeats=3):
    backend=LocalRuntime(slots=2,context=2048)
    await backend.start()
    try:
        await direct(backend,"Question: What is 2+2? Answer:",12,42)
        mix=[(f"Question {i}: provide an example of {topic}. Answer:",n,42)
             for i,(topic,n) in enumerate([("a binary tree",96),("a queue",12),("a hash map",96),("a stack",12),
                                            ("a database transaction",64),("a cache",12),("a graph",48),("a list",12)])]
        repeated=[("Question: Name three Python built-in data types. Answer:",32,42)]*8
        observations=[];equal=[]
        modes=[("direct",0,False),("fifo",1,False),("shortest",1,False),("shortest",2,False)]
        # Rotate order to reduce warmup/temperature drift; no hidden tuning on this run.
        for rep in range(repeats):
            for mode,con,cache in modes[rep%len(modes):]+modes[:rep%len(modes)]:
                s,_=await run_batch(backend,mix,mode,concurrency=con or 1,cache=cache)
                observations.append({"workload":"mixed_unique","repeat":rep,"mode":mode,"concurrency":con,"cache":cache,**s})
                print("mixed",rep,mode,con,s["success"],round(s["wall_s"],3),flush=True)
        # Explicit cache experiment, sequential repeated requests so reuse is possible.
        for rep in range(repeats):
            first=None
            order=[False,True] if rep%2==0 else [True,False]
            for cache in order:
                sc=Scheduler(backend,concurrency=1,queue_limit=16)
                n=await backend.tokenize(repeated[0][0]);rows=[];start=time.monotonic()
                try:
                    for p,t,s in repeated:
                        rows.append(await sc.result(sc.submit(p,n,t,s,cache=cache,timeout=30)))
                    result=summary(rows,time.monotonic()-start)
                    observations.append({"workload":"sequential_exact_repeat","repeat":rep,"mode":"fifo","concurrency":1,"cache":cache,**result})
                    texts=[r["text"] for r in rows]
                    if first is None:first=texts
                    else:equal.append(first==texts)
                    print("repeat",rep,cache,result["cache_hits"],round(result["wall_s"],3),flush=True)
                finally:await sc.close()
        return {"generated_at":datetime.now(timezone.utc).isoformat(),"model":MODEL_ID,"sha256":MODEL_SHA,
                "python":platform.python_version(),"system":platform.system(),"gpu_memory_at_end":gpu_memory(),
                "context_total":2048,"slots":2,"warming":"one request before trials","repeats":repeats,
                "repeat_output_exact_match":equal,"observations":observations,
                "limitations":["Local two-slot backend; no distributed serving","Small synthetic workloads; not a general speed claim",
                               "Direct vs scheduled measured in same process, including generation and scheduling but excluding tokenization and gateway",
                               "Exact cache serves identical deterministic request text, not KV caching; cache runs start empty",
                               "GPU memory reading is a snapshot not peak","No answer-quality benchmark; exact repeat output check only"]}
    finally:await backend.close()
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--repeats",type=int,default=3,choices=range(1,6))
    args=ap.parse_args();report=asyncio.run(benchmark(args.repeats))
    path=Path("runs");path.mkdir(exist_ok=True);file=path/("benchmark-"+datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")+".json")
    file.write_text(json.dumps(report,indent=2),encoding="utf-8");print(file)

