"""Process-exit supervision; no retry of interrupted token streams."""
from __future__ import annotations
import asyncio,time
from collections import deque
from runtime import LocalRuntime

class RuntimeUnavailable(RuntimeError):pass

class SupervisedRuntime:
    def __init__(self,slots=2,context=2048,factory=LocalRuntime,*,restart_limit=3,window_s=120,poll_s=.25):
        self.slots,self.context,self.factory=slots,context,factory
        self.restart_limit,self.window_s,self.poll_s=restart_limit,window_s,poll_s
        self.runtime=None;self.monitor=None;self.closed=False
        self.state="new";self.attempts=deque();self.restarts=0;self.failures=0;self.last_recovery_s=None
    async def start(self):
        self.state="starting"
        self.runtime=self.factory(slots=self.slots,context=self.context)
        try:await self.runtime.start()
        except BaseException:
            self.state="failed";await self.runtime.close();raise
        self.state="ready"
        self.monitor=asyncio.create_task(self._watch())
        return self
    def _live(self):
        return self.runtime is not None and self.runtime.process is not None and self.runtime.process.poll() is None
    def ready(self):return self.state=="ready" and self._live()
    def _get(self):
        if not self.ready():raise RuntimeUnavailable("Inference backend unavailable; retry later")
        return self.runtime
    async def tokenize(self,prompt):return await self._get().tokenize(prompt)
    async def stream(self,prompt,max_tokens,seed):
        # Capture a single process. If it exits, the request fails explicitly.
        # Do not splice another process's output into a partial response.
        runtime=self._get()
        async for frame in runtime.stream(prompt,max_tokens,seed):yield frame
    async def _watch(self):
        while not self.closed:
            await asyncio.sleep(self.poll_s)
            now=time.monotonic()
            while self.attempts and now-self.attempts[0]>=self.window_s:self.attempts.popleft()
            if self.ready():continue
            if len(self.attempts)>=self.restart_limit:
                self.state="circuit_open";continue
            self.state="restarting"
            self.attempts.append(now)
            old=self.runtime
            candidate=None
            try:
                if old is not None:await old.close()
                candidate=self.factory(slots=self.slots,context=self.context)
                self.runtime=candidate
                await candidate.start()
            except asyncio.CancelledError:
                if candidate is not None:await candidate.close()
                raise
            except Exception:
                self.failures+=1;self.state="degraded"
                if candidate is not None:await candidate.close()
                await asyncio.sleep(min(2**min(self.failures,3),8))
                continue
            self.restarts+=1;self.state="ready";self.last_recovery_s=time.monotonic()-now
    def metrics(self):
        return {"state":self.state,"ready":self.ready(),"successful_restarts":self.restarts,
                "failed_restarts":self.failures,"restart_attempts_in_window":len(self.attempts),
                "restart_limit":self.restart_limit,"restart_window_s":self.window_s,
                "last_recovery_s":self.last_recovery_s}
    async def close(self):
        self.closed=True;self.state="closed"
        if self.monitor:
            self.monitor.cancel();await asyncio.gather(self.monitor,return_exceptions=True)
            self.monitor=None
        if self.runtime:await self.runtime.close()

