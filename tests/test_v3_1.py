"""Offline product integration regressions for release reliability."""
import json

import httpx
import pytest

from app import create_app
from evidence import v3_product
from evidence.qwen import create_budget
from evidence.workflow import Workflow, WorkflowError
from evidence.sources import retrieve
from evaluation import v2_transport


@pytest.fixture
def product(tmp_path, monkeypatch):
    db = tmp_path / "ledger.sqlite3"
    monkeypatch.setattr(v2_transport, "DB", db)
    monkeypatch.setattr(v3_product, "DB", db)
    monkeypatch.setattr(v3_product, "sleep", lambda seconds: None)
    v2_transport.initialize()

    def setup(handler):
        monkeypatch.setattr(v2_transport, "POOL", httpx.MockTransport(handler))
        return v3_product.ProductProvider("fixture", create_budget(), lambda *args, **kwargs:None)

    return setup


def tool_response(name, arguments):
    return httpx.Response(200, json={
        "id":"fake", "object":"chat.completion", "created":0, "model":v2_transport.MODEL,
        "choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant",
        "content":None,"tool_calls":[{"id":"test","type":"function",
        "function":{"name":name,"arguments":arguments}}]}}],
        "usage":{"prompt_tokens":30,"completion_tokens":10,"total_tokens":40},
    })


@pytest.mark.parametrize("index",[0,999])
def test_repair_runs_schema_and_evidence_checks(product,tmp_path,index):
    record=retrieve("demo","")[0]
    calls=[]
    def handler(req):
        name=json.loads(req.content)["tools"][0]["function"]["name"]
        calls.append(name)
        if len(calls)==1:
            return httpx.Response(429,headers={"Retry-After":"1"},json={"error":{"message":"fixture"}})
        args=json.dumps(dict(record_id=record["id"],decision="include",reason="matches",passage_indices=[index]))[:-1]
        return tool_response(name,"{}" if name=="read_records" else args)

    provider=product(handler)
    flow=Workflow(tmp_path/"run.sqlite")
    task=flow.create("live","fixture","fixture",independent=True)
    try:
        result=flow.execute(task,provider=provider,snapshot=[record])
    finally:
        provider.client.close()
    row=result["rows"][0]
    assert calls==["read_records","read_records","submit_decisions"]
    assert row["v3_events"][-1]["repaired"]
    assert row["validation_status"]==("passed" if index==0 else "not_passed")
    assert row["decision"]==("include" if index==0 else "uncertain")
    assert sum("已通过片段校验" in e["note"] for e in result["events"])==int(index==0)
    with v2_transport.connect() as db:
        assert [r["status"] for r in db.execute("select status from requests order by id")]==[429,200,200]


def test_connection_unknown_is_never_replayed_on_resume(product,tmp_path):
    records=retrieve("demo","")[:2]
    current=[]
    def handler(req):
        name=json.loads(req.content)["tools"][0]["function"]["name"]
        current.append(name)
        if len(current)==1:
            raise httpx.ReadTimeout("unknown dispatch")
        return tool_response(name,"{}" if name=="read_records" else json.dumps(dict(
            record_id=records[1]["id"],decision="include",reason="matches",passage_indices=[0])))
    flow=Workflow(tmp_path/"run.sqlite")
    task=flow.create("live","fixture","fixture",independent=True)
    provider=product(handler)
    try:
        with pytest.raises(WorkflowError):
            flow.execute(task,provider=provider,snapshot=records)
    finally:
        provider.client.close()
    provider=product(handler)
    try:
        result=flow.execute(task,provider=provider)
    finally:
        provider.client.close()
    assert result["stage"]=="review"
    assert result["rows"][0]["validation_error"]=="UnsettledRequest"
    assert result["rows"][1]["validation_status"]=="passed"
    assert current==["read_records","read_records","submit_decisions"]
    with v2_transport.connect() as db:
        assert db.execute("select count(*) from requests where estimate is null").fetchone()[0]==1


def test_release_dashboard_and_fault_demo(tmp_path):
    app=create_app(tmp_path/"runs.sqlite")
    with app.test_client() as client:
        resp=client.get("/evaluation/v3")
        assert resp.status_code==200
        for value in ("278","222","44.8%","28.2","88","13"):
            assert value in resp.get_data(as_text=True)
        with client.session_transaction() as session:
            token=session["token"]
        demo=client.post("/runs",data=dict(mode="demo",fault_demo="yes",token=token))
        assert demo.status_code==303
        assert "可以从初筛继续" in client.get(demo.location).get_data(as_text=True)


@pytest.mark.parametrize("retry_after,expected",[("90",1),("1",2)])
def test_rate_limit_is_bounded_and_routed_to_review(product,tmp_path,retry_after,expected):
    calls=[]
    def handler(req):
        calls.append(req)
        return httpx.Response(429,headers={"Retry-After":retry_after},json={"error":{"message":"fixture"}})
    flow=Workflow(tmp_path/"run.sqlite")
    task=flow.create("live","fixture","fixture",independent=True)
    provider=product(handler)
    try:
        result=flow.execute(task,provider=provider,snapshot=retrieve("demo","")[:1])
    finally:
        provider.client.close()
    assert len(calls)==expected
    assert result["stage"]=="review"
    assert result["rows"][0]["validation_status"]=="not_passed"
    with v2_transport.connect() as db:
        assert db.execute("select count(*) from requests where status=429 and estimate is null").fetchone()[0]==expected
