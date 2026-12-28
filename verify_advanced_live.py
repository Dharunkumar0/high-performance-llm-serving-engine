"""Real loopback fault-injection and sustained-load verification. Local test only."""
from __future__ import annotations
import asyncio,collections,json,socket,time
from pathlib import Path
import httpx,uvicorn
from app import create_app
from benchmark import percentile

def frames(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]

async def wait_ready(client,seconds=120):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        try:
            if (await client.get("/health",timeout=1)).status_code==200:return
        except httpx.HTTPError:pass
        await asyncio.sleep(.25)
    raise RuntimeError("Gateway failed to recover")

async def run():
    app=create_app(concurrency=2,slots=2,policy="adaptive",queue_limit=12)
    sock=socket.socket();sock.bind(("127.0.0.1",0));sock.listen(128)
    port=sock.getsockname()[1]
    server=uvicorn.Server(uvicorn.Config(app,log_level="warning",access_log=False,timeout_graceful_shutdown=5))
    serve=asyncio.create_task(server.serve(sockets=[sock]))
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}",trust_env=False,timeout=45,
                    limits=httpx.Limits(max_connections=40,max_keepalive_connections=20)) as c:
            await wait_ready(c)
            print("Gateway ready",flush=True)
            # Opt-in duplicate requests share one generation; late arrivals replay earlier text.
            before=(await c.get("/metrics")).json()["counts"].get("backend_calls",0)
            payload={"prompt":"Question: Explain dynamic programming and give a Python example. Answer:","max_tokens":96,"cache":True,"stream":True}
            replies=await asyncio.gather(*(c.post("/generate",json=payload) for _ in range(4)))
            assert all(r.status_code==200 for r in replies)
            all_frames=[frames(r) for r in replies]
            texts=["".join(f["text"] for f in fs if f["type"]=="delta") for fs in all_frames]
            assert len(set(texts))==1 and all(fs[-1]["status"]=="ok" for fs in all_frames)
            m=(await c.get("/metrics")).json();calls=m["counts"]["backend_calls"]-before
            assert calls==1 and sum(fs[-1]["coalesced"] for fs in all_frames)==3
            print("Dedup: four clients, one backend call",flush=True)
            Path("runs").mkdir(exist_ok=True);Path("runs/v2-live-dedup-checkpoint.json").write_text(json.dumps({"clients":4,"backend_calls":calls,"exact_match":True}),encoding="utf-8")
            # Fixed open-loop sustained arrivals, 80 requests / 20 seconds.
            start=time.monotonic();out=[];telemetry=[]
            async def sample():
                while True:
                    try:telemetry.append((await c.get("/metrics",timeout=3)).json())
                    except httpx.HTTPError:pass
                    await asyncio.sleep(.5)
            sampler=asyncio.create_task(sample())
            async def one(i):
                await asyncio.sleep(max(0,start+i/4-time.monotonic()))
                now=time.monotonic()
                try:
                    resp=await c.post("/generate",json={"prompt":f"Question {i}: Explain a stack data structure. Answer:","max_tokens":[12,24,48,16][i%4],"stream":False,"timeout":8.0})
                    data=resp.json();out.append({"http":resp.status_code,"status":data.get("status","rejected"),"latency_s":time.monotonic()-now,"tokens":data.get("output_tokens",0)})
                except httpx.HTTPError:out.append({"http":0,"status":"transport_error","latency_s":time.monotonic()-now,"tokens":0})
            try:await asyncio.gather(*(one(i) for i in range(80)))
            finally:sampler.cancel();await asyncio.gather(sampler,return_exceptions=True)
            wall=time.monotonic()-start
            statuses=collections.Counter(x["status"] for x in out)
            success=[x for x in out if x["status"]=="ok"]
            assert len(out)==80 and success and not statuses.get("transport_error")
            assert all(s["running"]<=2 and s["queued"]<=12 and s["queued_tokens"]<=s["queued_token_budget"] for s in telemetry)
            await asyncio.sleep(.25)
            end=(await c.get("/metrics")).json()
            assert end["running"]==0 and end["queued"]==0
            r=await c.post("/generate",json={"prompt":"Question: Name a color. Answer:","max_tokens":8,"stream":False})
            assert r.json()["status"]=="ok"
            gpu=[s["gpu"]["used_mib"] for s in telemetry if s.get("gpu")]
            checkpoint={"dedup_clients":4,"dedup_backend_calls":calls,"exact_match":True,"stress_statuses":dict(statuses),"offered_requests":80,"wall_s":wall,"max_sampled_vram_mib":max(gpu) if gpu else None,"post_load_recovery":"ok"}
            Path("runs").mkdir(exist_ok=True);Path("runs/v2-live-checkpoint.json").write_text(json.dumps(checkpoint,indent=2),encoding="utf-8")
            print("Stress checkpoint saved",checkpoint,flush=True)
            await asyncio.sleep(.2)
            # Exit only the idle, owned inference child. The previous live active-stream
            # fault attempt was interrupted by a laptop disconnection/restart, so do
            # not repeat an active GPU process termination on this laptop.
            supervisor=app.state.backend;old=supervisor.runtime.process
            old_pid=old.pid;assert old.poll() is None
            assert app.state.engine.metrics()["running"]==0
            fault_start=time.monotonic();old.terminate()
            await asyncio.to_thread(old.wait,10)
            await wait_ready(c,120)
            elapsed=time.monotonic()-fault_start
            new=supervisor.runtime.process
            assert new.pid!=old_pid and new.poll() is None
            m=(await c.get("/metrics")).json();assert m["runtime"]["successful_restarts"]==1
            r=await c.post("/generate",json={"prompt":"Question: Name a prime number. Answer:","max_tokens":8,"stream":False})
            assert r.status_code==200 and r.json()["status"]=="ok"
            print("Idle inference exit test: automatic recovery",round(elapsed,2),"s",flush=True)

            report={"status":"PASS","dedup_clients":4,"dedup_backend_calls":calls,"dedup_exact_match":True,
                    "idle_exit_recovery":True,"active_stream_fault":"Simulated only; previous real active-fault run interrupted by laptop restart.",
                    "automatic_restarts":1,"recovery_elapsed_s":elapsed,"post_crash_request":"ok",
                    "stress":{"offered_requests":80,"offered_rate_per_s":4,"wall_s":wall,"statuses":dict(statuses),
                              "successful_per_s":len(success)/wall,"successful_p95_http_s":percentile([x["latency_s"] for x in success],.95),
                              "max_sampled_vram_mib":max(gpu) if gpu else None,"max_sampled_queue":max((s["queued"] for s in telemetry),default=0),
                              "post_load_request":"ok","note":"Actual loopback HTTP, fixed arrivals; 429 and timeouts are explicit outcomes, not successes. Memory sampled, not true peak."},
                    "metrics_prompt_free":payload["prompt"] not in json.dumps(end),"adaptive_dispatch":{k:v for k,v in end["counts"].items() if k.startswith("dispatch_")}}
            assert report["metrics_prompt_free"];print(json.dumps(report,indent=2),flush=True)
            return report
    finally:
        server.should_exit=True
        try:await asyncio.wait_for(serve,20)
        except asyncio.TimeoutError:serve.cancel();await asyncio.gather(serve,return_exceptions=True)
        sock.close()

if __name__=="__main__":
    data=asyncio.run(run());Path("ADVANCED_LIVE_VALIDATION.json").write_text(json.dumps(data,indent=2),encoding="utf-8")

