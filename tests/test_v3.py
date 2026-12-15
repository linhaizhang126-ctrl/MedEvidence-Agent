import json
from pathlib import Path
from types import SimpleNamespace
import httpx
import pytest
from langchain_core.messages import AIMessage
from evidence.screening import Decision
from evidence.v3_screen import arguments, accepted, returned_calls
from evaluation.v3_audit import close_rows
from evaluation.v3_metrics import summarize
from evaluation import v2_transport as transport
from app import create_app


def proposal(indices):
    return dict(record_id="1",decision="include",reason="Matches criteria.",passage_indices=indices)


def test_observed_missing_outer_brace_only():
    valid={"rows":[proposal([0])]}
    assert close_rows(json.dumps(valid)[:-1])==(valid,True)
    assert close_rows(json.dumps(valid))==(valid,False)
    with pytest.raises(ValueError):close_rows('{"rows":[{"reason":"unterminated')
    with pytest.raises(ValueError):close_rows('{"wrong":[{}]')


def test_flat_repair_cannot_create_evidence():
    value,fixed=arguments(json.dumps(proposal([]))[:-1])
    assert fixed
    with pytest.raises(ValueError):accepted({"id":"1","passages":["text"]},value)
    with pytest.raises(ValueError):arguments(json.dumps(proposal([0]))[:-1],False)


def test_adapter_reads_normalized_and_invalid_tool_calls():
    ok=AIMessage(content="",tool_calls=[dict(id="a",name="read_records",args={})])
    assert json.loads(returned_calls(ok)[0]["function"]["arguments"])=={}
    bad=AIMessage(content="",invalid_tool_calls=[dict(id="b",name="submit_decisions",args="{",error="invalid")])
    assert returned_calls(bad)[0]["function"]["arguments"]=="{"


def test_retention_requires_persisted_referral():
    rows=[dict(label="include",prediction=p,queued=q,seconds=1,cost=0) for p,q in
          (("include",False),("exclude",False),("failed",False),("uncertain",True))]
    result=summarize(rows)
    assert result["recall"]==.25 and result["retained"]==.5 and result["review"]==.25


def test_v3_cap_shared_with_all_product_runs(tmp_path,monkeypatch):
    monkeypatch.setattr(transport,"DB",tmp_path/"budget.sqlite")
    transport.initialize()
    with transport.connect() as db:
        db.execute("insert into requests(run,reserve) values(?,?)",("v3/test/old",19_999_999_999))
    def blocked(request):pytest.fail("Should stop before sending")
    with httpx.Client(transport=transport.LedgerTransport("v3/product/other",httpx.MockTransport(blocked))) as client:
        with pytest.raises(RuntimeError,match="incremental"):
            client.post(transport.BASE_URL+"/chat/completions",json=dict(model=transport.MODEL,enable_thinking=False,max_tokens=512))


def test_evaluation_home_and_blind_missing_case(tmp_path):
    client=create_app(tmp_path/"local.sqlite3").test_client()
    assert client.get("/evaluation/v3").status_code==200
    assert client.get("/evaluation/v3/blind/100000").status_code==404
    assert client.get("/evaluation/v3/trials?pmid=invalid").status_code==400

def test_orphan_recovery_preserves_paid_uncertainty_and_reclaims_unsent(tmp_path,monkeypatch):
    from evaluation import v3_resume as resume
    from evaluation import v3_run
    monkeypatch.setattr(transport,"DB",tmp_path/"ledger.sqlite3")
    monkeypatch.setattr(resume,"DB",transport.DB)
    monkeypatch.setattr(resume,"OUT",tmp_path)
    monkeypatch.setattr(resume,"CACHE",tmp_path)
    monkeypatch.setattr(resume,"configured_key",lambda:"fixture")
    monkeypatch.setattr(resume,"fingerprint",lambda:{"fixture":"fixed"})
    (tmp_path/"freeze.json").write_text(json.dumps({"files":{"fixture":"fixed"},"D":"none"}))
    (tmp_path/"records.json").write_text("[]")
    v3_run.init()
    with transport.connect() as db:
        for run in ("v3/test/paid","v3/test/unsent"):
            db.execute("insert into v3_trials(run,status) values(?,'running')",(run,))
        db.execute("insert into requests(run,reserve) values('v3/test/paid',900)")
    resume.main()
    resume.main()
    with transport.connect() as db:
        assert [tuple(r) for r in db.execute("select run,status,error,review from v3_trials")]==[("v3/test/paid","finished","interrupted",1)]
        assert db.execute("select count(*) from v3_review").fetchone()[0]==1
        assert db.execute("select sum(reserve) from requests").fetchone()[0]==900


def test_product_queues_evidence_error_without_automatic_exclusion(monkeypatch):
    from evidence.v3_product import ProductProvider
    provider=ProductProvider.__new__(ProductProvider)
    provider.inner=SimpleNamespace(run="")
    provider.run="task"
    provider.mode="C2"
    provider.event=lambda *args, **kwargs:None
    monkeypatch.setattr(ProductProvider,"_has_unsettled_request",lambda self:False)
    provider.budget=SimpleNamespace(halted=False)
    def invalid(record,scope,events):
        events.append({"invalid":"fixture"})
        raise ValueError("evidence")
    monkeypatch.setattr(provider,"_screen",invalid)
    row=provider.screen_record({"id":"1","passages":["sample"]},"scope")[0]
    assert row["decision"]=="uncertain" and row["ai_status"]=="failed"
    assert row["v3_events"]==[{"invalid":"fixture"}] and row["evidence"]==[]
