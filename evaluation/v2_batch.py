"""Real PubMed worklist. Process to 20, 50, 100 checkpoints under the same V2 ledger."""
import argparse
from contextlib import contextmanager
import csv
import io
import json
import time
from tempfile import TemporaryDirectory
from pathlib import Path
import httpx
from langchain_openai import ChatOpenAI
from evidence.qwen import BASE_URL,configured_key
from evidence.sources import retrieve
from evidence.workflow import Workflow,export_csv
from evidence.trace import AgentTrace
from .v2_transport import MODEL,DB,LedgerTransport,initialize,connect

ROOT=Path(__file__).resolve().parents[1]
QUERY="(hypertension[Title/Abstract]) AND (exercise[Title/Abstract] OR aerobic training[Title/Abstract]) AND 2015:2025[dp]"
SCOPE="Screen abstracts for original randomized studies of adults with hypertension and aerobic exercise versus usual care or no exercise reporting blood pressure. Exclude reviews. If information is insufficient use uncertain. Reason in one short clause."


class BatchProvider:
    model=MODEL
    def __init__(self,key,run_id):
        self.transport=LedgerTransport("batch/"+run_id)
        self.client=httpx.Client(transport=self.transport,timeout=30,trust_env=False)
        self.key=key

    @contextmanager
    def task_trace(self,run_id,emit):
        self.transport.guard=getattr(emit,"check_dispatch",None)
        try:yield
        finally:self.transport.guard=None

    def chat(self):
        return ChatOpenAI(model=MODEL,temperature=0,base_url=BASE_URL,api_key=self.key,
            http_client=self.client,timeout=30,max_retries=0,stream_usage=False,streaming=False,
            use_responses_api=False,extra_body={"enable_thinking":False,"max_tokens":512})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    initialize()
    flow=Workflow(ROOT/"instance/runs.sqlite3")
    manifest=DB.with_name("batch.json")
    if not manifest.exists():
        records=retrieve("live",QUERY,limit=100)
        if len({r["id"] for r in records})!=100:raise SystemExit("Incomplete PubMed retrieval")
        task=flow.create("live",QUERY,SCOPE,limit=100,independent=True,question="成人高血压患者有氧运动对血压有何作用？")
        flow._advance(flow.get(task),"retrieved","V2 真实百篇 PubMed 检索",records=records)
        state={"run_id":task,"pmids":[r["id"] for r in records],"milestones":[]}
        manifest.write_text(json.dumps(state),encoding="utf8")
    state=json.loads(manifest.read_text(encoding="utf8"))
    task=state["run_id"]
    if not args.execute:return
    provider=BatchProvider(configured_key(),task)
    start=time.monotonic()
    try:
        for target in (20,50,100):
            if any(x["target"]==target for x in state["milestones"]):continue
            while len(flow.get(task)["rows"])<target:
                count=len(flow.get(task)["rows"])
                run=flow.execute(task,provider=provider,max_papers=min(10,target-count))
                if len(run["rows"])<=count:raise SystemExit("No progress; inspect task errors.")
            run=flow.get(task)
            rows=run["rows"]
            with TemporaryDirectory() as folder:
                qa=Workflow(Path(folder)/"qa.sqlite")
                q=qa.create("live",QUERY,SCOPE,limit=100)
                subset=[r for r in run["records"] if r["id"] in {a["id"] for a in rows}]
                qa._advance(qa.get(q),"retrieved","QA replay",records=subset)
                qa._advance(qa.get(q),"review","QA replay",rows=rows)
                done=qa.review(q,{r["id"]:r["decision"] for r in rows})
                parsed=list(csv.DictReader(io.StringIO(export_csv(done).decode("utf-8-sig"))))
                assert len(parsed)==target
            state["milestones"].append({"target":target,"completed":len(rows),"qa_csv_rows":len(parsed),
                "elapsed_this_invocation":time.monotonic()-start,"stage":run["stage"],
                "located":sum(p in r["passages"] for r in rows for p in r["evidence"]),
                "citations":sum(len(r["evidence"]) for r in rows)})
            manifest.write_text(json.dumps(state,indent=2),encoding="utf8")
            print(target,"done",flush=True)
    finally:provider.client.close()


if __name__=="__main__":main()
