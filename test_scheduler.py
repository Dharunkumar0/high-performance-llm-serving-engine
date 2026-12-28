import asyncio, unittest
from runtime import Delta
from scheduler import Scheduler,Overloaded,InvalidRequest

class Fake:
    def __init__(self):self.calls=[];self.active=0;self.peak=0
    async def stream(self,prompt,max_tokens,seed):
        self.calls.append(prompt);self.active+=1;self.peak=max(self.active,self.peak)
        try:
            await asyncio.sleep(.03 if prompt!="slow" else .4)
            if prompt=="fail":raise RuntimeError("backend failed")
            yield Delta(text=prompt)
            await asyncio.sleep(.01)
            yield Delta(done=True,tokens=min(2,max_tokens))
        finally:self.active-=1
class Tests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.b=Fake();self.s=Scheduler(self.b,concurrency=1,queue_limit=2)
    async def asyncTearDown(self):await self.s.close()
    async def test_shortest(self):
        a=self.s.submit("first",2,2);b=self.s.submit("long",100,16);c=self.s.submit("short",1,1)
        await asyncio.gather(*(self.s.result(j) for j in [a,b,c]))
        self.assertEqual(self.b.calls,["first","short","long"])
    async def test_fifo(self):
        self.s.policy="fifo";a=self.s.submit("first",2,2);b=self.s.submit("long",100,16);c=self.s.submit("short",1,1)
        await asyncio.gather(*(self.s.result(j) for j in [a,b,c]));self.assertEqual(self.b.calls,["first","long","short"])
    async def test_aging(self):
        self.s.aging=0
        a=self.s.submit("first",2);b=self.s.submit("long",100);c=self.s.submit("short",1)
        await asyncio.gather(*(self.s.result(j) for j in [a,b,c]))
        self.assertEqual(self.b.calls,["first","long","short"])
    async def test_queue_limit(self):
        a=self.s.submit("first",1);b=self.s.submit("second",1);c=self.s.submit("third",1)
        with self.assertRaises(Overloaded):self.s.submit("fourth",1)
        self.assertEqual(self.s.metrics()["counts"]["rejected"],1)
    async def test_token_budget(self):
        self.s.queued_token_budget=100
        self.s.submit("first",20,16)
        self.s.submit("second",20,16)
        with self.assertRaises(Overloaded):self.s.submit("overload",80,16)
        self.assertLessEqual(self.s.metrics()["queued_tokens"],100)
    async def test_context_guard(self):
        with self.assertRaises(InvalidRequest):self.s.submit("too-long",1010,19)
    async def test_max_tokens_guard(self):
        with self.assertRaises(InvalidRequest):self.s.submit("too-many",10,129)
    async def test_cache_opt_in(self):
        a=await self.s.result(self.s.submit("same",2,4,cache=True))
        b=await self.s.result(self.s.submit("same",2,4,cache=True))
        c=await self.s.result(self.s.submit("same",2,4,cache=False))
        self.assertFalse(a["cache_hit"]);self.assertTrue(b["cache_hit"]);self.assertFalse(c["cache_hit"])
        self.assertEqual(a["text"],b["text"]);self.assertEqual(len(self.b.calls),2)
    async def test_cache_key_parameters(self):
        for t,seed in [(4,42),(4,43),(5,42)]:await self.s.result(self.s.submit("same",2,t,seed,cache=True))
        self.assertEqual(len(self.b.calls),3)
    async def test_cache_expiry(self):
        self.s.cache_ttl=0
        for _ in range(2):await self.s.result(self.s.submit("same",2,cache=True))
        self.assertEqual(len(self.b.calls),2)
    async def test_cache_bound(self):
        self.s.max_cache=1
        for p in ("a","b","a"):await self.s.result(self.s.submit(p,1,cache=True))
        self.assertEqual(len(self.b.calls),3)
        self.assertEqual(len(self.s.cache),1)
    async def test_queued_cancel(self):
        a=self.s.submit("slow",1);b=self.s.submit("cancelme",1)
        self.s.cancel(b);r=await self.s.result(b)
        self.assertEqual(r["status"],"cancelled");self.assertNotIn("cancelme",self.b.calls)
    async def test_running_timeout(self):
        a=self.s.submit("slow",1,timeout=.11);r=await self.s.result(a)
        self.assertEqual(r["status"],"timeout")
        b=self.s.submit("next",1);self.assertEqual((await self.s.result(b))["status"],"ok")
    async def test_queued_timeout(self):
        a=self.s.submit("slow",1);b=self.s.submit("next",1,timeout=.1)
        self.assertEqual((await self.s.result(b))["status"],"timeout")
        self.assertNotIn("next",self.b.calls)
    async def test_failure_recovery(self):
        a=self.s.submit("fail",1);b=self.s.submit("ok",1)
        self.assertEqual((await self.s.result(a))["status"],"backend_error")
        self.assertEqual((await self.s.result(b))["status"],"ok")
    async def test_concurrency(self):
        self.s.concurrency=2
        a=self.s.submit("a",1);b=self.s.submit("b",1);c=self.s.submit("c",1)
        await asyncio.gather(*(self.s.result(j) for j in [a,b,c]))
        self.assertEqual(self.b.peak,2)
    async def test_metrics_no_prompt_or_text(self):
        p="private test prompt";await self.s.result(self.s.submit(p,4))
        self.assertNotIn(p,str(self.s.metrics()))
    async def test_close(self):
        a=self.s.submit("slow",1);b=self.s.submit("queued",1)
        await self.s.close()
        self.assertEqual(a.outcome["status"],"shutdown");self.assertEqual(b.outcome["status"],"shutdown")
        with self.assertRaises(Overloaded):self.s.submit("closed",1)
if __name__=="__main__":unittest.main()

