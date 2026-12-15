import json
import httpx
import pytest
from evaluation import v2_transport as transport
from evaluation.v2_report import metrics
from evidence.sources import retrieve
from evidence.workflow import Workflow,WorkflowError


def test_durable_budget_keeps_unknown_across_runs(tmp_path,monkeypatch):
    monkeypatch.setattr(transport,"DB",tmp_path/"budget.sqlite")
    monkeypatch.setattr(transport,"CAP",5_000_000)
    transport.initialize()
    def disconnect(request):raise httpx.RemoteProtocolError("fixture")
    body=dict(model=transport.MODEL,enable_thinking=False,max_tokens=512)
    url=transport.BASE_URL+"/chat/completions"
    with httpx.Client(transport=transport.LedgerTransport("job1",httpx.MockTransport(disconnect))) as client:
        with pytest.raises(httpx.RemoteProtocolError):client.post(url,json=body)
    with httpx.Client(transport=transport.LedgerTransport("job2",httpx.MockTransport(disconnect))) as client:
        with pytest.raises(RuntimeError,match="cumulative"):client.post(url,json=body)
    with transport.connect() as db:
        row=db.execute("select * from requests").fetchone()
        assert row["estimate"] is None and row["reserve"]>0 and row["error"]=="RemoteProtocolError"
        assert db.execute("select count(*) from requests").fetchone()[0]==1


def test_stale_review_cannot_replace_newer_draft(tmp_path):
    flow=Workflow(tmp_path/"test.sqlite")
    run=flow.execute(flow.create("demo"))
    pmid=run["rows"][0]["id"]
    flow.save_review(run["id"],pmid,"uncertain","first","keep",expected_version="0")
    with pytest.raises(WorkflowError,match="刷新"):
        flow.save_review(run["id"],pmid,"include","stale","",expected_version="0")
    with pytest.raises(WorkflowError,match="刷新"):
        flow.review(run["id"],{r["id"]:r["decision"] for r in run["rows"]},expected_version="0")
    assert flow.get(run["id"])["rows"][0]["review_note"]=="keep"


def test_v2_fails_and_abstentions_remain_in_recall_denominator():
    m=metrics([dict(label="include",prediction=p,seconds=1) for p in ("include","exclude","uncertain",None)])
    assert m["recall"]==m["accuracy"]==0.25 and m["coverage"]==0.5
    assert m["confusion"]["include"]["failed"]==1 and m["p95_seconds"]==1
