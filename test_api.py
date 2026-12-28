import json,unittest
from fastapi.testclient import TestClient
from app import create_app
from runtime import Delta
class FakeBackend:
    def __init__(self,slots):self.calls=0
    async def start(self):return self
    async def close(self):pass
    async def tokenize(self,p):return len(p.split())+1
    async def stream(self,p,max_tokens,seed):
        self.calls+=1;yield Delta(text="local test");yield Delta(done=True,tokens=2)
class ApiTests(unittest.TestCase):
    def test_live_api_contract(self):
        with TestClient(create_app(runtime_factory=FakeBackend)) as c:
            self.assertEqual(c.get("/health").status_code,200)
            self.assertIn("Local LLM Serving Engine",c.get("/").text)
            body={"prompt":"test","stream":False,"cache":True}
            a=c.post("/generate",json=body)
            self.assertEqual(a.status_code,200);self.assertEqual(a.json()["text"],"local test")
            b=c.post("/generate",json={**body,"stream":True})
            frames=[json.loads(line[6:]) for line in b.text.splitlines() if line.startswith("data: ")]
            self.assertEqual(frames[0]["text"],"local test");self.assertTrue(frames[-1]["cache_hit"])
            self.assertEqual(c.get("/metrics").json()["counts"]["ok"],2)
            self.assertEqual(c.post("/generate",json={"prompt":"x","max_tokens":129}).status_code,422)
            self.assertEqual(c.post("/generate",json={"prompt":"x "*1030,"max_tokens":16}).status_code,422)
    def test_advanced_report_and_dashboard(self):
        from pathlib import Path
        with TestClient(create_app(runtime_factory=FakeBackend)) as c:
            self.assertIn("Advanced v2 verification",c.get("/").text)
            report=c.get("/advanced")
            self.assertEqual(report.status_code,200)
            if Path(__file__).with_name("ADVANCED_SUMMARY.json").exists():
                self.assertTrue(report.json()["available"])
                self.assertEqual(report.json()["live"]["stress"]["statuses"]["ok"],80)
if __name__=="__main__":unittest.main()

