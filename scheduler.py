"""Bounded, single-event-loop scheduler with opt-in exact coalescing."""
from __future__ import annotations
import asyncio,hashlib,json,time,uuid
from dataclasses import dataclass,field
from collections import OrderedDict,deque,Counter
from typing import Any

class Overloaded(Exception):pass
class InvalidRequest(Exception):pass

@dataclass(eq=False)
class Job:
    prompt:str
    prompt_tokens:int
    max_tokens:int
    seed:int
    cache:bool
    timeout:float
    created:float=field(default_factory=time.monotonic)
    id:str=field(default_factory=lambda:uuid.uuid4().hex)
    events:asyncio.Queue=field(default_factory=asyncio.Queue)
    started:float|None=None
    first:float|None=None
    timer:Any=None
    outcome:dict|None=None
    group:Any=None
    coalesced:bool=False
    @property
    def cost(self):return self.prompt_tokens+self.max_tokens
    @property
    def key(self):
        return hashlib.sha256(json.dumps([self.prompt,self.max_tokens,self.seed],separators=(",",":"),ensure_ascii=False).encode()).hexdigest()

@dataclass(eq=False)
class Generation:
    prompt:str
    prompt_tokens:int
    max_tokens:int
    seed:int
    cache:bool
    key:str|None
    created:float
    id:str=field(default_factory=lambda:uuid.uuid4().hex)
    subscribers:dict=field(default_factory=dict)
    parts:list=field(default_factory=list)
    started:float|None=None
    task:asyncio.Task|None=None
    abort:str="cancelled"
    @property
    def cost(self):return self.prompt_tokens+self.max_tokens

class Scheduler:
    def __init__(self,backend,*,concurrency=1,queue_limit=16,context=1024,policy="shortest",
                 max_cache=64,cache_ttl=120,aging=1.5,queued_token_budget=8192,
                 deduplicate=True,max_subscribers=32,client_limit=64,short_cost=64,backlog_threshold=3):
        if not (1<=concurrency<=2 and 1<=queue_limit<=128 and context>=256):
            raise ValueError("Invalid resource bounds")
        if policy not in ("fifo","shortest","adaptive"):raise ValueError("Unknown scheduling policy")
        if not 1<=max_subscribers<=64 or not 1<=client_limit<=256:raise ValueError("Invalid subscriber bounds")
        if not 1<=short_cost<=context or not 1<=backlog_threshold<=128:raise ValueError("Invalid adaptive limits")
        if not 0<=max_cache<=256 or not 0<=cache_ttl<=3600:raise ValueError("Invalid cache limits")
        self.backend,self.concurrency,self.queue_limit,self.context=backend,concurrency,queue_limit,context
        self.policy,self.max_cache,self.cache_ttl,self.aging=policy,max_cache,cache_ttl,aging
        if not 1<=queued_token_budget<=131072:raise ValueError("Invalid queued token budget")
        self.queued_token_budget=queued_token_budget
        self.deduplicate,self.max_subscribers,self.client_limit=deduplicate,max_subscribers,client_limit
        self.short_cost,self.backlog_threshold=short_cost,backlog_threshold
        self.pending=[];self.running={};self.inflight={};self.cache=OrderedDict()
        self.history=deque(maxlen=500);self.generation_history=deque(maxlen=500)
        self.counts=Counter();self.closed=False;self.gpu_pressure=False
    def _reject(self,message):
        self.counts["rejected"]+=1;raise Overloaded(message)
    def _live_clients(self):
        return sum(len(g.subscribers) for g in [*self.pending,*self.running.values()])
    def submit(self,prompt,prompt_tokens,max_tokens=64,seed=42,cache=False,timeout=15):
        if self.closed:self._reject("Scheduler closed")
        if not isinstance(prompt,str) or not prompt or len(prompt)>6000:raise InvalidRequest("Prompt must contain 1-6000 characters")
        if type(prompt_tokens) is not int or not 1<=prompt_tokens<=self.context:raise InvalidRequest("Invalid prompt token count")
        if type(max_tokens) is not int or not 1<=max_tokens<=128:raise InvalidRequest("max_tokens must be 1-128")
        if prompt_tokens+max_tokens+8>self.context:raise InvalidRequest("Request exceeds per-slot context budget")
        if type(seed) is not int or not 0<=seed<2**31:raise InvalidRequest("Invalid seed")
        if type(timeout) not in (int,float) or not 0.1<=timeout<=60:raise InvalidRequest("Timeout must be 0.1-60 s")
        j=Job(prompt,prompt_tokens,max_tokens,seed,bool(cache),timeout)
        if j.cache:
            item=self.cache.get(j.key)
            if item and time.monotonic()-item[0]<self.cache_ttl:
                self.counts["accepted"]+=1
                self.cache.move_to_end(j.key);j.started=j.first=time.monotonic()
                j.events.put_nowait({"type":"delta","text":item[1]})
                self._finish(j,"ok",item[1],item[2],True)
                return j
            if item:self.cache.pop(j.key,None)
        if self._live_clients()>=self.client_limit:self._reject("Client limit reached; retry later")
        group=self.inflight.get(j.key) if j.cache and self.deduplicate else None
        if group is not None:
            if len(group.subscribers)>=self.max_subscribers:self._reject("Identical-request subscriber limit reached")
            self.counts["accepted"]+=1;self.counts["coalesced"]+=1
            j.coalesced=True
            self._subscribe(group,j)
            return j
        if len(self.pending)>=self.queue_limit or sum(g.cost for g in self.pending)+j.cost>self.queued_token_budget:
            self._reject("Queue or token budget full; retry later")
        self.counts["accepted"]+=1
        group=Generation(j.prompt,j.prompt_tokens,j.max_tokens,j.seed,j.cache,j.key if j.cache and self.deduplicate else None,j.created)
        self._subscribe(group,j)
        self.pending.append(group)
        if group.key is not None:self.inflight[group.key]=group
        self._dispatch()
        return j
    def _subscribe(self,g,j):
        j.group=g;g.subscribers[j.id]=j
        if g.started is not None:
            j.started=max(g.started,j.created)
            if g.parts:
                j.first=time.monotonic()
                j.events.put_nowait({"type":"delta","text":"".join(g.parts)})
        j.timer=asyncio.get_running_loop().call_later(j.timeout,self.cancel,j,"timeout")
    def _choose(self):
        now=time.monotonic()
        return min(self.pending,key=lambda g:(g.created,) if self.policy=="fifo" else
            (0,g.created) if now-g.created>=self.aging else (1,g.cost,g.created))
    def set_gpu_memory(self,used,total):
        # Conservative admission only; never kill running work or change model.
        self.gpu_pressure=bool(total and used is not None and used/total>=.9)
        self._dispatch()
    def _effective_limit(self):
        if self.policy!="adaptive" or self.concurrency==1:return self.concurrency
        if self.gpu_pressure:return 1
        workload=[*self.running.values(),*self.pending]
        if len(self.pending)<self.backlog_threshold and workload and all(g.cost<=self.short_cost for g in workload):
            return 1
        return self.concurrency
    def _dispatch(self):
        while not self.closed and self.pending and len(self.running)<self._effective_limit():
            g=self._choose();self.pending.remove(g)
            g.started=time.monotonic()
            for j in g.subscribers.values():j.started=max(g.started,j.created)
            self.running[g.id]=g
            if self.policy=="adaptive":
                self.counts["dispatch_parallel" if len(self.running)>1 else "dispatch_serial"]+=1
            g.task=asyncio.create_task(self._execute(g))
            g.task.add_done_callback(lambda task,group=g:self._cleanup(group,task))
    def _unindex(self,g):
        if g.key is not None and self.inflight.get(g.key) is g:self.inflight.pop(g.key,None)
    def _cleanup(self,g,task):
        self.running.pop(g.id,None);self._unindex(g)
        for j in list(g.subscribers.values()):self._finish(j,g.abort)
        g.subscribers.clear()
        self._dispatch()
    async def _execute(self,g):
        tokens=None;length=0
        self.counts["backend_calls"]+=1
        try:
            async for frame in self.backend.stream(g.prompt,g.max_tokens,g.seed):
                if frame.text:
                    length+=len(frame.text)
                    if length>32768 or len(g.parts)>=512:raise RuntimeError("Backend output size bound")
                    g.parts.append(frame.text)
                    for j in list(g.subscribers.values()):
                        if j.first is None:j.first=time.monotonic()
                        j.events.put_nowait({"type":"delta","text":frame.text})
                if frame.done:tokens=frame.tokens
            if tokens is None:raise RuntimeError("Missing completion frame")
            result="".join(g.parts)
            self.counts["backend_completions"]+=1;self.counts["backend_generated_tokens"]+=tokens
            self.generation_history.append({"finished_at":time.time(),"output_tokens":tokens})
            if g.cache and g.subscribers and self.max_cache and self.cache_ttl>0:
                key=hashlib.sha256(json.dumps([g.prompt,g.max_tokens,g.seed],separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
                self.cache[key]=(time.monotonic(),result,tokens);self.cache.move_to_end(key)
                while len(self.cache)>self.max_cache:self.cache.popitem(last=False)
            self._unindex(g)
            for j in list(g.subscribers.values()):self._finish(j,"ok",result,tokens)
        except asyncio.CancelledError:
            for j in list(g.subscribers.values()):self._finish(j,g.abort)
            raise
        except Exception:
            self.counts["backend_failures"]+=1;self._unindex(g)
            for j in list(g.subscribers.values()):self._finish(j,"backend_error")
        finally:g.subscribers.clear()
    def cancel(self,j,reason="cancelled"):
        if j.outcome is not None:return
        g=j.group
        if g is None:return
        g.subscribers.pop(j.id,None)
        self._finish(j,reason)
        if not g.subscribers:
            self._unindex(g);g.abort=reason
            if g in self.pending:self.pending.remove(g);self._dispatch()
            elif g.task:g.task.cancel()
    def _finish(self,j,status,text="",tokens=0,cache_hit=False):
        if j.outcome is not None:return
        if j.timer:j.timer.cancel()
        end=time.monotonic()
        report={"id":j.id,"status":status,"latency_s":end-j.created,
                "queue_s":(j.started if j.started is not None else end)-j.created,
                "ttft_s":None if j.first is None else j.first-j.created,
                "output_tokens":tokens,"cache_hit":cache_hit,"coalesced":j.coalesced,"finished_at":time.time()}
        self.history.append(report)
        self.counts[status]+=1
        if cache_hit:self.counts["cache_hit"]+=1
        j.group=None;j.outcome={**report,"text":text}
        j.events.put_nowait({"type":"done",**report})
    async def result(self,j):
        while True:
            event=await j.events.get()
            if event["type"]=="done":return j.outcome
    def metrics(self):
        now=time.time()
        window=[r for r in self.history if r["status"]=="ok" and r["finished_at"]>=now-60]
        return {"policy":self.policy,"concurrency":self.concurrency,"effective_limit":self._effective_limit(),"context":self.context,
                "queued":len(self.pending),"running":len(self.running),"active_clients":self._live_clients(),"queue_limit":self.queue_limit,
                "queued_tokens":sum(g.cost for g in self.pending),"queued_token_budget":self.queued_token_budget,
                "reserved_running_tokens":sum(g.cost for g in self.running.values()),
                "last_60s_delivered_tokens":sum(r["output_tokens"] for r in window),
                "last_60s_generated_tokens":sum(r["output_tokens"] for r in self.generation_history if r["finished_at"]>=now-60),
                "gpu_pressure":self.gpu_pressure,"cache_entries":len(self.cache),"counts":dict(self.counts),"recent":list(self.history)}
    async def close(self):
        self.closed=True
        for g in list(self.pending):
            for j in list(g.subscribers.values()):self.cancel(j,"shutdown")
        tasks=[]
        for g in list(self.running.values()):
            for j in list(g.subscribers.values()):self.cancel(j,"shutdown")
            if g.task:tasks.append(g.task)
        if tasks:await asyncio.gather(*tasks,return_exceptions=True)
        self.cache.clear();self.inflight.clear()

