import asyncio,unittest
from scheduler import Scheduler,Overloaded
from runtime import Delta
from supervisor import SupervisedRuntime,RuntimeUnavailable
from test_scheduler import Fake

async def wait_for(check,seconds=1):
    deadline=asyncio.get_running_loop().time()+seconds
    while not check():
        if asyncio.get_running_loop().time()>deadline:raise AssertionError("Condition timed out")
        await asyncio.sleep(.01)

class SlowBackend:
    def __init__(self):self.calls=0;self.started=asyncio.Event();self.first=asyncio.Event();self.release=asyncio.Event()
    async def stream(self,p,n,seed):
        self.calls+=1;self.started.set()
        yield Delta(text="first ")
        self.first.set()
        await self.release.wait()
        if p=="fail":raise RuntimeError("backend error")
        yield Delta(text="second");yield Delta(done=True,tokens=2)

class DedupTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):self.b=SlowBackend();self.s=Scheduler(self.b,concurrency=2,queue_limit=4)
    async def asyncTearDown(self):await self.s.close()
    async def test_simultaneous_duplicate_single_backend_call(self):
        jobs=[self.s.submit("sample",2,cache=True) for _ in range(5)]
        await self.b.first.wait();self.b.release.set()
        rows=await asyncio.gather(*(self.s.result(j) for j in jobs))
        self.assertEqual(self.b.calls,1);self.assertEqual({r["text"] for r in rows},{"first second"})
        self.assertEqual(sum(r["coalesced"] for r in rows),4)
        self.assertEqual(self.s.metrics()["last_60s_generated_tokens"],2)
        self.assertEqual(self.s.metrics()["last_60s_delivered_tokens"],10)
    async def test_late_join_replays_prefix(self):
        a=self.s.submit("one",1,cache=True);await self.b.first.wait()
        b=self.s.submit("one",1,cache=True)
        self.assertEqual((await b.events.get())["text"],"first ")
        self.b.release.set()
        self.assertEqual((await b.events.get())["text"],"second")
        done=await b.events.get();self.assertEqual(done["status"],"ok")
        self.assertEqual((await self.s.result(a))["text"],"first second")
    async def test_cancel_leader_does_not_cancel_follower(self):
        a=self.s.submit("one",1,cache=True);await self.b.first.wait()
        b=self.s.submit("one",1,cache=True);self.s.cancel(a)
        self.assertEqual((await self.s.result(a))["status"],"cancelled")
        self.b.release.set();self.assertEqual((await self.s.result(b))["status"],"ok")
        self.assertEqual(self.b.calls,1)
    async def test_independent_follower_timeout(self):
        a=self.s.submit("one",1,cache=True,timeout=1);await self.b.first.wait()
        b=self.s.submit("one",1,cache=True,timeout=.1)
        self.assertEqual((await self.s.result(b))["status"],"timeout")
        self.b.release.set();self.assertEqual((await self.s.result(a))["status"],"ok")
    async def test_no_coalescing_without_opt_in(self):
        a=self.s.submit("one",1);b=self.s.submit("one",1)
        self.b.release.set();await asyncio.gather(self.s.result(a),self.s.result(b))
        self.assertEqual(self.b.calls,2)
    async def test_dedup_disabled_reference(self):
        self.s.deduplicate=False
        a=self.s.submit("one",1,cache=True);b=self.s.submit("one",1,cache=True)
        self.b.release.set();await asyncio.gather(self.s.result(a),self.s.result(b))
        self.assertEqual(self.b.calls,2)
    async def test_failure_broadcast_not_cached(self):
        a=self.s.submit("fail",1,cache=True);b=self.s.submit("fail",1,cache=True);self.b.release.set()
        results=await asyncio.gather(self.s.result(a),self.s.result(b))
        self.assertEqual([r["status"] for r in results],["backend_error","backend_error"])
        self.assertFalse(self.s.cache)
    async def test_subscriber_limit(self):
        self.s.max_subscribers=2
        a=self.s.submit("one",1,cache=True);b=self.s.submit("one",1,cache=True)
        with self.assertRaises(Overloaded):self.s.submit("one",1,cache=True)
    async def test_last_cancel_frees_active_slot(self):
        a=self.s.submit("one",1,cache=True);await self.b.started.wait()
        b=self.s.submit("one",1,cache=True);self.s.cancel(a);self.s.cancel(b)
        await wait_for(lambda:len(self.s.running)==0)
        self.assertFalse(self.s.inflight);self.assertFalse(self.s.cache)
    async def test_keys_differ_by_parameters(self):
        a=self.s.submit("one",1,4,1,True);b=self.s.submit("one",1,4,2,True)
        self.b.release.set();await asyncio.gather(self.s.result(a),self.s.result(b))
        self.assertEqual(self.b.calls,2)

class AdaptiveTest(unittest.IsolatedAsyncioTestCase):
    async def test_short_low_backlog_serial(self):
        b=Fake();s=Scheduler(b,concurrency=2,policy="adaptive",queue_limit=8)
        try:
            a=s.submit("a",1,8);c=s.submit("b",1,8)
            await asyncio.gather(s.result(a),s.result(c));self.assertEqual(b.peak,1)
        finally:await s.close()
    async def test_long_requests_parallel(self):
        b=Fake();s=Scheduler(b,concurrency=2,policy="adaptive",queue_limit=8)
        try:
            a=s.submit("a",20,80);c=s.submit("b",20,80)
            await asyncio.gather(s.result(a),s.result(c));self.assertEqual(b.peak,2)
        finally:await s.close()
    async def test_critical_gpu_pressure_limits_concurrency(self):
        b=Fake();s=Scheduler(b,concurrency=2,policy="adaptive",queue_limit=8)
        try:
            s.set_gpu_memory(3900,4096);a=s.submit("a",20,80);c=s.submit("b",20,80)
            await asyncio.gather(s.result(a),s.result(c));self.assertEqual(b.peak,1)
            s.set_gpu_memory(1300,4096);a=s.submit("c",20,80);c=s.submit("d",20,80)
            await asyncio.gather(s.result(a),s.result(c));self.assertEqual(b.peak,2)
        finally:await s.close()
    async def test_backlog_enables_two_slots(self):
        b=SlowBackend();s=Scheduler(b,concurrency=2,policy="adaptive",queue_limit=8)
        try:
            jobs=[s.submit(str(i),1,8) for i in range(5)]
            await wait_for(lambda:len(s.running)==2)
            b.release.set();await asyncio.gather(*(s.result(j) for j in jobs))
        finally:await s.close()

class FakeProcess:
    def __init__(self):self.dead=False
    def poll(self):return 1 if self.dead else None
class FakeRuntime:
    def __init__(self,slots,context,fail=False):self.process=None;self.fail=fail
    async def start(self):
        if self.fail:raise RuntimeError("startup failed")
        self.process=FakeProcess();return self
    async def close(self):
        if self.process:self.process.dead=True
    async def tokenize(self,p):return 1
    async def stream(self,p,n,seed):yield Delta(text="ok");yield Delta(done=True,tokens=1)

class RecoveryTest(unittest.IsolatedAsyncioTestCase):
    async def test_process_exit_and_restart(self):
        s=SupervisedRuntime(factory=FakeRuntime,poll_s=.01)
        await s.start()
        try:
            old=s.runtime;old.process.dead=True
            with self.assertRaises(RuntimeUnavailable):await s.tokenize("a")
            await wait_for(lambda:s.ready() and s.runtime is not old)
            self.assertEqual(s.metrics()["successful_restarts"],1)
            self.assertEqual(await s.tokenize("a"),1)
        finally:await s.close()
    async def test_active_failure_not_replayed_after_restart(self):
        class FaultRuntime(FakeRuntime):
            async def stream(self,p,n,seed):
                yield Delta(text="partial ")
                self.process.dead=True
                raise RuntimeError("process exited")
        counter=0
        def factory(**kw):
            nonlocal counter
            counter+=1
            return FaultRuntime(**kw) if counter==1 else FakeRuntime(**kw)
        supervisor=SupervisedRuntime(factory=factory,poll_s=.01)
        await supervisor.start()
        scheduler=Scheduler(supervisor,concurrency=1,queue_limit=4)
        try:
            first=scheduler.submit("one",1,cache=True)
            frame=await first.events.get()
            self.assertEqual(frame["text"],"partial ")
            outcome=await scheduler.result(first)
            self.assertEqual(outcome["status"],"backend_error")
            self.assertEqual(scheduler.metrics()["counts"]["backend_calls"],1)
            self.assertFalse(scheduler.cache)
            await wait_for(lambda:supervisor.ready() and supervisor.restarts==1)
            second=scheduler.submit("one",1,cache=True)
            self.assertEqual((await scheduler.result(second))["text"],"ok")
            self.assertEqual(scheduler.metrics()["counts"]["backend_calls"],2)
        finally:
            await scheduler.close();await supervisor.close()
    async def test_restart_budget_circuit(self):
        s=SupervisedRuntime(factory=FakeRuntime,poll_s=.01,restart_limit=1,window_s=10)
        await s.start()
        try:
            s.runtime.process.dead=True;await wait_for(lambda:s.restarts==1)
            s.runtime.process.dead=True;await wait_for(lambda:s.state=="circuit_open")
            self.assertFalse(s.ready());self.assertEqual(s.restarts,1)
        finally:await s.close()
    async def test_initial_failure_stops(self):
        s=SupervisedRuntime(factory=lambda **kw:FakeRuntime(**kw,fail=True),poll_s=.01)
        with self.assertRaises(RuntimeError):await s.start()
        await s.close()
    async def test_closed_no_restart(self):
        s=SupervisedRuntime(factory=FakeRuntime,poll_s=.01);await s.start();await s.close()
        await asyncio.sleep(.03);self.assertEqual(s.state,"closed");self.assertEqual(s.restarts,0)

if __name__=="__main__":unittest.main()

