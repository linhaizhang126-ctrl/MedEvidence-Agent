import json
import sqlite3
from uuid import uuid4

import httpx
import pytest

from evidence import telemetry as otel
from evidence.fault_attribution import StageFault, classify, replay
from evidence.observability import latency, metrics
from evidence.workflow import Workflow
from evidence.sources import DEMO_QUERY, DEMO_SCOPE


def test_real_sdk_traceparent_is_persisted_and_resumed(tmp_path, monkeypatch):
    monkeypatch.setenv("EVIDENCE_OTEL_DB", str(tmp_path / "test.telemetry.sqlite3"))
    flow = Workflow(tmp_path / "test-runs.sqlite3")
    with otel.span("http.request", attrs={"http.method": "POST", "prompt": "PRIVATE"}) as http:
        run_id = flow.create("demo", DEMO_QUERY, DEMO_SCOPE)
        with otel.task_span(flow, run_id, "queue.submit"):
            pass
        http_id = f"{http.get_span_context().span_id:016x}"
    with flow.connection() as db:
        parent = otel.stored(db, run_id)
    with otel.task_span(flow, run_id, "worker.claim"):
        with otel.span("paper.screen") as screen:
            assert screen.get_span_context().is_valid
    records = {row["name"]: row for row in otel.query(run_id)}
    assert parent.split("-")[1] == records["worker.claim"]["trace_id"]
    assert records["task.create"]["parent_id"] == http_id
    assert records["queue.submit"]["parent_id"] == records["task.create"]["span_id"]
    assert records["worker.claim"]["parent_id"] == records["task.create"]["span_id"]
    assert records["paper.screen"]["parent_id"] == records["worker.claim"]["span_id"]
    assert "PRIVATE" not in repr(otel.query())
    assert otel.query(uuid4().hex) == []


def test_unknown_and_zero_usage_and_metric_denominators():
    jobs = [{"state": state, "processed": 2, "referred": 1, "created": 1, "started": 2}
            for state in ("review", "complete", "failed", "cancelled")]
    model = {"name": "gen_ai.chat", "attrs": {}, "start_ns": 0, "end_ns": 1_000_000}
    known_zero = {**model, "attrs": {"gen_ai.usage.input_tokens": 0}}
    tool = {**model, "name": "tool.call", "status": "ERROR", "attrs": {"fault.category": "tool_parameters"}}
    result = metrics(jobs, [model, known_zero, tool])
    assert result["automatic_success"] == {"numerator": 2, "denominator": 3, "value": 2 / 3}
    assert result["human_complete"]["value"] == 0.5
    assert result["paper_failure"]["value"] == 0.5
    assert result["tool_failure"]["value"] == 1
    assert result["tokens"]["input_tokens"] == {"total_known": 0, "known_calls": 1, "unknown_calls": 1}
    assert result["tokens"]["output_tokens"]["total_known"] is None
    assert result["queue_wait"] == {"n": 4, "mean_ms": 1000, "p95_ms": 1000}
    assert metrics(jobs, [])["model_calls_observed"] is None
    assert latency(list(range(1, 21)))["p95_ms"] == 19


@pytest.mark.parametrize(("exception", "category"), [
    (json.JSONDecodeError("secret", "{", 1), "json_parse"),
    (httpx.ReadTimeout("secret"), "network"),
    (sqlite3.OperationalError("secret"), "database"),
    (StageFault("tool_selection", "secret"), "tool_selection"),
    (StageFault("cost_unknown", "secret"), "cost_unknown"),
])
def test_fault_replay_retains_category_only(tmp_path, monkeypatch, exception, category):
    monkeypatch.setenv("EVIDENCE_OTEL_DB", str(tmp_path / "test.telemetry.sqlite3"))
    with pytest.raises(type(exception)), otel.span("test.fault"):
        raise exception
    assert classify(exception) == category
    rows = otel.query()
    assert "secret" not in repr(rows)
    assert replay(rows)[0]["category"] == category
