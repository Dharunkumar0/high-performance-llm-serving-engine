"""Managed localhost llama.cpp process and token streaming adapter."""
from __future__ import annotations
import asyncio, hashlib, json, os, pathlib, secrets, socket, subprocess, tempfile, time
from dataclasses import dataclass
import httpx

MODEL_SHA="6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
MODEL_ID="Qwen2.5-1.5B-Instruct Q4_K_M"
RUNTIME=pathlib.Path(os.getenv("LLM_SERVING_RUNTIME",r"D:\AI-Scientist-Runtime"))

@dataclass(frozen=True)
class Delta:
    text: str=""
    done: bool=False
    tokens: int=0

class LocalRuntime:
    def __init__(self, slots=2, context=2048):
        if slots not in (1,2) or context//slots < 1024:
            raise ValueError("Use 1–2 slots with at least 1024 tokens per slot")
        self.slots,self.context=slots,context
        self.process=None
        self.client=None
        self.log=None
        self.key=secrets.token_urlsafe(24)
    async def start(self):
        model=RUNTIME/"qwen2.5-1.5b-instruct-q4_k_m.gguf"
        server=RUNTIME/"llama"/"llama-server.exe"
        def digest():
            with model.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
        if not server.is_file() or not model.is_file(): raise RuntimeError("Local model/runtime not found; see README")
        if await asyncio.to_thread(digest)!=MODEL_SHA: raise RuntimeError("Model checksum mismatch")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0)); self.port=sock.getsockname()[1]
        self.log=tempfile.TemporaryFile(mode="w+b")
        try:
            args=[str(server),"-m",str(model),"--host","127.0.0.1","--port",str(self.port),
                  "--api-key",self.key,"--no-webui","--device","Vulkan0","-ngl","99","-c",
                  str(self.context),"-np",str(self.slots),"-t","4"]
            self.process=subprocess.Popen(args,cwd=server.parent,stdout=self.log,stderr=self.log,
                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            self.client=httpx.AsyncClient(base_url=f"http://127.0.0.1:{self.port}",
                headers={"Authorization":"Bearer "+self.key},timeout=httpx.Timeout(45,connect=2),
                trust_env=False,limits=httpx.Limits(max_connections=12,max_keepalive_connections=8))
            deadline=time.monotonic()+120
            while time.monotonic()<deadline:
                if self.process.poll() is not None: raise RuntimeError("llama.cpp exited during startup")
                try:
                    if (await self.client.get("/health",timeout=1)).status_code==200: return self
                except httpx.HTTPError: pass
                await asyncio.sleep(.4)
            raise RuntimeError("llama.cpp startup timeout")
        except BaseException:
            await self.close();raise
    async def close(self):
        if self.client is not None:
            await self.client.aclose();self.client=None
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try: await asyncio.to_thread(self.process.wait,5)
                except subprocess.TimeoutExpired:
                    self.process.kill();await asyncio.to_thread(self.process.wait)
            self.process=None
        if self.log is not None:
            self.log.close();self.log=None
    async def tokenize(self,prompt):
        r=await self.client.post("/tokenize",json={"content":prompt,"add_special":True})
        r.raise_for_status()
        value=r.json()["tokens"]
        if not isinstance(value,list):raise RuntimeError("Unexpected tokenizer reply")
        return len(value)
    async def stream(self,prompt,max_tokens,seed):
        payload={"prompt":prompt,"n_predict":max_tokens,"seed":seed,"temperature":0,
                 "stream":True,"cache_prompt":False}
        finished=False
        async with self.client.stream("POST","/completion",json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"): continue
                data=line[5:].strip()
                if data=="[DONE]":break
                obj=json.loads(data)
                if obj.get("error"):raise RuntimeError("Backend generation error")
                text=obj.get("content","")
                if text:
                    if not isinstance(text,str):raise RuntimeError("Invalid backend token")
                    yield Delta(text=text)
                if obj.get("stop") is True:
                    n=obj.get("tokens_predicted",obj.get("timings",{}).get("predicted_n"))
                    if not isinstance(n,int) or not 0<=n<=max_tokens: raise RuntimeError("Invalid backend token count")
                    finished=True;yield Delta(done=True,tokens=n);break
        if not finished:raise RuntimeError("Backend ended without final frame")

