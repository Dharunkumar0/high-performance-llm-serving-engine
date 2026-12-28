"""Second predeclared mixed workload with FIFO-2 as an equal-concurrency control."""
import asyncio,json,statistics,time,hashlib
from pathlib import Path
from runtime import LocalRuntime,MODEL_ID,MODEL_SHA
from benchmark import run_batch,direct,gpu_memory
from datetime import datetime,timezone

WORKLOAD=[
("Explain database indexing and give an example. Answer:",80,123),
("Define a binary search tree in one sentence. Answer:",15,123),
("Write a short explanation of how a CPU and GPU differ. Answer:",80,123),
("State one benefit of unit tests. Answer:",12,123),
("Explain the trade-offs between consistency and availability. Answer:",64,123),
("Give one example of a Python dictionary. Answer:",16,123),
("Summarize why a cache may invalidate data after a time limit. Answer:",64,123),
("What is a deadlock? Answer:",16,123),
("Describe how a compiler transforms code, with a simple example. Answer:",80,123),
("Name one sorting algorithm. Answer:",12,123),
("Explain how a queue might be used in a web service. Answer:",64,123),
("What is a checksum? Answer:",12,123),
]
MODES=[("direct",0),("fifo",2),("shortest",2)]
async def go():
    backend=LocalRuntime(slots=2,context=2048);await backend.start()
    obs=[]
    try:
        await direct(backend,"Question: What is a thread? Answer:",12,123)
        for trial in range(3):
            for mode,con in MODES[trial:]+MODES[:trial]:
                summary,rows=await run_batch(backend,WORKLOAD,mode,concurrency=con or 1)
                short=[r for r,w in zip(rows,WORKLOAD) if w[1]<=16 and r["status"]=="ok"]
                summary["short_requests_p50_latency_s"]=statistics.median([r["latency_s"] for r in short]) if short else None
                obs.append({"trial":trial,"mode":mode,"concurrency":con,**summary})
                print(trial,mode,summary["success"],round(summary["wall_s"],3),flush=True)
        return {"timestamp":datetime.now(timezone.utc).isoformat(),"model":MODEL_ID,"sha256":MODEL_SHA,
                "workload_sha256":hashlib.sha256(json.dumps(WORKLOAD).encode()).hexdigest(),
                "slots":2,"repeats":3,"gpu_memory_snapshot":gpu_memory(),"observations":obs,
                "limits":"Predeclared synthetic workload; 12 requests submitted together, tokenization excluded, raw text completion; model may stop early. Not compute-matched for direct versus scheduler; FIFO/shortest use equal 2 active slots. Not a production QoS claim."}
    finally:await backend.close()
if __name__=="__main__":
    data=asyncio.run(go());Path("SECOND_WORKLOAD_RESULTS.json").write_text(json.dumps(data,indent=2),encoding="utf-8")

