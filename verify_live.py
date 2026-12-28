"""Actual loopback HTTP integration with real model; no paid or hosted APIs."""
from __future__ import annotations
import asyncio, httpx, os, sys, socket, subprocess, tempfile, time, json
from pathlib import Path
from collections import Counter

async def verify(port):
    url=f"http://127.0.0.1:{port}"
    async with httpx.AsyncClient(base_url=url,trust_env=False,timeout=45,
             limits=httpx.Limits(max_connections=32,max_keepalive_connections=16)) as c:
        deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            try:
                if (await c.get("/health",timeout=1)).status_code==200:break
            except httpx.HTTPError:pass
            await asyncio.sleep(.35)
        else:raise RuntimeError("Gateway not ready")
        assert "Local LLM Serving Engine" in (await c.get("/")).text
        assert (await c.get("/benchmark")).json()["available"]
        base={"prompt":"Question: What is 2+2? Answer:","max_tokens":16,"cache":True,"stream":True}
        a=await c.post("/generate",json=base);a.raise_for_status()
        frames=[json.loads(s[6:]) for s in a.text.splitlines() if s.startswith("data: ")]
        assert frames[-1]["status"]=="ok" and not frames[-1]["cache_hit"]
        assert any(f["type"]=="delta" for f in frames)
        b=await c.post("/generate",json={**base,"stream":False});b.raise_for_status()
        assert b.json()["cache_hit"] and b.json()["text"]=="".join(f["text"] for f in frames if f["type"]=="delta")
        assert (await c.post("/generate",json={"prompt":"word "*1200,"max_tokens":16})).status_code==422
        # Simultaneous arrivals with tiny queue; prompt texts unique. Verify controlled rejection and recovery.
        async def one(i):
            response=await c.post("/generate",json={"prompt":f"Question {i}: Explain trees in programming. Answer:","max_tokens":64,"stream":False,"timeout":30.0})
            return response.status_code, response.json().get("status")
        result=await asyncio.gather(*(one(i) for i in range(20)))
        counts=Counter(status for status,out in result)
        assert counts[429]>0 and counts[200]>0 and set(counts)<= {200,429}
        assert all(out=="ok" for status,out in result if status==200)
        # Real deadline and recovery: tiny timeout, 128-token request should be interrupted.
        t=await c.post("/generate",json={"prompt":"Write a long explanation of databases.","max_tokens":128,"stream":False,"timeout":.1})
        assert t.status_code==200 and t.json()["status"]=="timeout"
        await asyncio.sleep(.5)
        recovered=await c.post("/generate",json={"prompt":"Question: Name a color. Answer:","max_tokens":8,"stream":False,"timeout":30.0})
        assert recovered.status_code==200 and recovered.json()["status"]=="ok"
        await asyncio.sleep(.1)
        m=(await c.get("/metrics")).json()
        assert m["queued"]==0 and m["running"]==0 and m["counts"]["rejected"]>=counts[429]
        return {"status":"PASS","streaming":True,"cached_response_exact_match":True,"context_rejected":True,
                "burst_requests":20,"burst_http_status":dict(counts),"timeout":True,"post_timeout_recovery":True,
                "gpu":m["gpu"],"counts":m["counts"],"no_prompt_in_metrics": "Question: What is 2+2?" not in json.dumps(m)}

if __name__=="__main__":
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
    env={**os.environ,"LLM_SLOTS":"2","LLM_CONCURRENCY":"2","LLM_QUEUE_LIMIT":"4"}
    with tempfile.TemporaryFile(mode="w+b") as log:
        proc=subprocess.Popen([sys.executable,"-m","uvicorn","app:app","--host","127.0.0.1","--port",str(port),"--no-access-log"],
                env=env,stdout=log,stderr=log,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            report=asyncio.run(verify(port));assert report["no_prompt_in_metrics"]
            Path("LIVE_VALIDATION.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
            print(json.dumps(report,indent=2))
        finally:
            # Uvicorn receives a graceful local shutdown via CTRL_BREAK_EVENT only on a process group;
            # use a test-only parent-managed server lifecycle instead of killing unrelated processes.
            # Process tree belongs exclusively to this test. Windows taskkill /T ensures owned llama child exits.
            if proc.poll() is None:
                subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"],capture_output=True,timeout=15)
                proc.wait(timeout=15)

