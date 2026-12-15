import json
from contextlib import nullcontext
from types import SimpleNamespace
import pytest
from evidence.workflow import Workflow, WorkflowError
from evidence.sources import retrieve
from evidence.reporting import report_bytes
from evidence.screening import DemoChatModel, screen
from evaluation.metrics import score


def test_resume_after_one_paper(tmp_path,monkeypatch):
    flow=Workflow(tmp_path/"test.sqlite")
    rs=retrieve("demo","")
    task=flow.create("live","exercise","scope",independent=True)
    seen=[]
    def fault(records,scope,model,trace):
        seen.append(records[0]["id"])
        if len(seen)==2:
            raise TimeoutError()
        return screen(records,scope,model,trace)
    monkeypatch.setattr("evidence.workflow.screen",fault)
    p=SimpleNamespace(model="qwen-plus",task_trace=lambda *a:nullcontext(),chat=DemoChatModel)
    with pytest.raises(WorkflowError):
        flow.execute(task,snapshot=rs,provider=p)
    assert len(flow.get(task)["rows"])==1
    flow=Workflow(tmp_path/"test.sqlite")
    run=flow.execute(task,provider=p)
    assert seen.count(rs[0]["id"])==1 and run["stage"]=="review"
    done=flow.review(task,{r["id"]:r["decision"] for r in run["rows"]},{rs[0]["id"]:"test note"})
    assert json.loads(report_bytes(done,"json"))["rows"][0]["review_note"]=="test note"
    assert b"test note" in report_bytes(done,"md")


def test_abstentions_and_unconfirmed_labels():
    sample={"reference_label":"include","human_confirmed":True}
    assert score([{**sample,"decision":"uncertain"}])["coverage"]==0
    assert score([{**sample,"decision":"uncertain"}])["recall"]==0
    assert score([{**sample,"human_confirmed":False}])["accuracy"] is None


def test_review_draft_survives_restart_and_exports(tmp_path):
    from app import create_app
    db=tmp_path/"work.sqlite"
    flow=Workflow(db)
    run_id=flow.create("demo")
    run=flow.execute(run_id)
    row=run["rows"][0]
    flow.save_review(run_id,row["id"],"uncertain","short evidence","needs review")
    flow=Workflow(db)
    saved=flow.get(run_id)["rows"][0]
    assert saved["decision"]==row["decision"] and saved["reviewed_decision"]=="uncertain"
    client=create_app(db).test_client()
    assert client.get("/evaluation").status_code==200
    assert client.get(f"/runs/{run_id}/report.json").status_code==409
    assert "needs review" in client.get(f"/runs/{run_id}").get_data(as_text=True)
    run=flow.get(run_id)
    flow.review(run_id,{r["id"]:r.get("reviewed_decision",r["decision"]) for r in run["rows"]},
                {row["id"]:"needs review"},{row["id"]:"short evidence"})
    for fmt in ["json","md"]:
        response=client.get(f"/runs/{run_id}/report.{fmt}")
        assert response.status_code==200 and b"needs review" in response.data


def test_twenty_synthetic_records_and_duplicate_start(tmp_path):
    import sqlite3
    from evidence.workflow import export_csv
    flow=Workflow(tmp_path/"batch.sqlite")
    task=flow.create("live","fixture","fixture",limit=20,independent=True)
    lock=sqlite3.connect(flow.database.with_name(flow.database.name+"."+task+".lock"))
    lock.execute("BEGIN IMMEDIATE")
    with pytest.raises(WorkflowError,match="正在执行"):
        flow.execute(task)
    lock.close()
    records=[dict(retrieve("demo","")[0],id="SYN-"+str(i)) for i in range(20)]
    p=SimpleNamespace(model="demo",task_trace=lambda *a:nullcontext(),chat=DemoChatModel)
    run=flow.execute(task,provider=p,snapshot=records)
    assert len(run["rows"])==20 and run["stage"]=="review"
    done=flow.review(task,{r["id"]:r["decision"] for r in run["rows"]})
    import csv,io
    assert len(list(csv.DictReader(io.StringIO(export_csv(done).decode("utf-8-sig")))))==20


def test_failed_record_can_go_to_manual_review(tmp_path,monkeypatch):
    flow=Workflow(tmp_path/"manual.sqlite")
    run_id=flow.create("live","query","scope",independent=True)
    records=retrieve("demo","")[:2]
    def refuse_first(batch,scope,model,trace):
        if batch[0]["id"]==records[0]["id"]:
            raise ValueError("injected rejected evidence")
        return screen(batch,scope,model,trace)
    monkeypatch.setattr("evidence.workflow.screen",refuse_first)
    p=SimpleNamespace(model="demo",task_trace=lambda *a:nullcontext(),chat=DemoChatModel)
    partial=flow.execute(run_id,provider=p,snapshot=records)
    assert partial["stage"]=="retrieved" and len(partial["rows"])==1
    run=flow.execute(run_id,manual=True,pmid=records[0]["id"])
    assert run["stage"]=="review"
    failed=next(r for r in run["rows"] if r["id"]==records[0]["id"])
    assert failed["decision"]=="uncertain" and not failed["evidence"] and not failed["location_verified"]
