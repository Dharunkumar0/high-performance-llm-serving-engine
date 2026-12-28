"""V2 policy and coalescing ablations. All runs use the same verified local GPU model."""
from __future__ import annotations
import asyncio,collections,json,statistics,time
from pathlib import Path
from datetime import datetime,timezone
from scheduler import Scheduler,Overloaded
from runtime import LocalRuntime,MODEL_ID,MODEL_SHA
from benchmark import percentile,direct,gpu_memory

SHORT=[(i//2*.65,f"Question {i}: Name a programming data type. Answer:",12,123) for i in range(24)]
MIX=[(i/9,f"Question {i}: Explain {['trees','caches','databases','queues','hash tables','binary search'][i%6]}. Answer:",
      [12,64,16,48,24][i%5],123) for i in range(40)]
DUPLICATE=[(0,"Question: Explain why binary search is efficient. Answer:",48,123)]*8

async def trial(backend,workload,policy,*,dedup=False,cache=False):
    nmap={p:await backend.tokenize(p) for p in dict.fromkeys(row[1] for row in workload)}
    engine=Scheduler(backend,concurrency=2,queue_limit=12,policy=policy,deduplicate=dedup,max_cache=0)
    start=time.monotonic();rows=[];snapshots=[]
    async def sample():
        while True:
            snapshots.append(engine.metrics());await asyncio.sleep(.15)
    async def one(row):
        offset,p,n,seed=row
        await asyncio.sleep(max(0,start+offset-time.monotonic()))
        actual=time.monotonic()
        try:
            j=engine.submit(p,nmap[p],n,seed,cache=cache,timeout=12)
            out=await engine.result(j)
        except Overloaded:out={"status":"rejected","output_tokens":0,"latency_s":time.monotonic()-actual,"ttft_s":None,"text":""}
        return {**out,"arrival_lag_s":actual-start-offset}
    monitor=asyncio.create_task(sample())
    try:
        rows=await asyncio.gather(*(one(row) for row in workload));wall=time.monotonic()-start
        metrics=engine.metrics();m=metrics["counts"];ok=[x for x in rows if x["status"]=="ok"]
        assert all(r["queued"]<=12 and r["running"]<=2 for r in snapshots)
        result={"offered":len(rows),"success":len(ok),"statuses":dict(collections.Counter(r["status"] for r in rows)),
            "wall_s":wall,"successful_per_s":len(ok)/wall,
            "p50_latency_s":percentile([r["latency_s"] for r in ok],.5),
            "p95_latency_s":percentile([r["latency_s"] for r in ok],.95),
            "p95_ttft_s":percentile([r["ttft_s"] for r in ok if r["ttft_s"] is not None],.95),
            "p95_arrival_lag_s":percentile([r["arrival_lag_s"] for r in rows],.95),
            "backend_calls":m.get("backend_calls",0),"backend_completions":m.get("backend_completions",0),
            "generated_tokens":m.get("backend_generated_tokens",0),
            "delivered_tokens":sum(r["output_tokens"] for r in ok),"coalesced":m.get("coalesced",0),
            "dispatch_serial":m.get("dispatch_serial",0),"dispatch_parallel":m.get("dispatch_parallel",0),
            "max_sampled_queue":max((s["queued"] for s in snapshots),default=0)}
        return result,[r["text"] for r in rows]
    finally:
        monitor.cancel();await asyncio.gather(monitor,return_exceptions=True);await engine.close()

async def main():
    backend=LocalRuntime(slots=2,context=2048);await backend.start()
    observations=[];exact=[]
    def checkpoint():
        Path('runs').mkdir(exist_ok=True)
        f=Path('runs/v2-benchmark-checkpoint.tmp');f.write_text(json.dumps({'observations':observations,'duplicate_outputs_equal':exact},indent=2),encoding='utf-8');f.replace(Path('runs/v2-benchmark-checkpoint.json'))
    try:
        await direct(backend,"Question: What is a stack? Answer:",12,123)
        for name,work in [("short_pairs",SHORT),("mixed_saturated",MIX)]:
            for rep in range(2):
                for mode in (["shortest","adaptive"] if rep==0 else ["adaptive","shortest"]):
                    result,_=await trial(backend,work,mode)
                    observations.append({"workload":name,"trial":rep,"policy":mode,"dedup":False,**result})
                    checkpoint()
                    print(name,rep,mode,result["statuses"],round(result["wall_s"],2),flush=True)
        for rep in range(3):
            first=None
            for enabled in ([False,True] if rep%2==0 else [True,False]):
                result,texts=await trial(backend,DUPLICATE,"shortest",dedup=enabled,cache=True)
                observations.append({"workload":"identical_burst_cache_disabled","trial":rep,"policy":"shortest","dedup":enabled,**result})
                if first is None:first=texts
                else:exact.append(first==texts)
                assert result["success"]==8 and result["backend_calls"]==(1 if enabled else 8)
                checkpoint()
                print("dedup",rep,enabled,result["backend_calls"],round(result["wall_s"],2),flush=True)
        return {"created_at":datetime.now(timezone.utc).isoformat(),"model":MODEL_ID,"model_sha256":MODEL_SHA,
                "model_slots":2,"gpu_memory_snapshot":gpu_memory(),"observations":observations,"duplicate_outputs_equal":exact,
                "limits":["Synthetic fixed open-loop arrivals; tokenizer excluded; same two-slot runtime",
                          "Adaptive uses a declared heuristic (short cost <=64, backlog 3, GPU pressure at >=90%); no learned optimum",
                          "GPU pressure path unit-tested; no artificial memory exhaustion",
                          "Request coalescing test disables persistent cache to isolate shared in-flight work",
                          "Latency percentiles include successful requests only; inspect failure outcomes alongside latency",
                          "Two trials per workload policy; three paired trials for coalescing; not universal speed claims"]}
    finally:await backend.close()

if __name__=="__main__":
    data=asyncio.run(main());Path("ADVANCED_BENCHMARK_RESULTS.json").write_text(json.dumps(data,indent=2),encoding="utf-8")

