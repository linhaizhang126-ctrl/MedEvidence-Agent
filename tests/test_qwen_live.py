import json

import httpx
import pytest

from evidence.deepseek import BudgetExceeded
from evidence.qwen import BASE_URL, MODEL, Qwen, create_budget, workspace_base_url
from evidence.sources import retrieve
from evidence.workflow import Workflow
from verification.run_qwen_live import TASK_IDS, budget_fen, check_basic, validate


def test_budget_confirmation_values():
    assert budget_fen("0.23") == 23
    for value in ("0", "2.01", "0.001", "NaN", "secret"):
        with pytest.raises(ValueError):
            budget_fen(value)


def test_remote_protocol_failure_retains_last_wire_phase():
    events = []

    def disconnect(request):
        request.extensions["trace"]("http11.receive_response_headers.started", {})
        raise httpx.RemoteProtocolError("test disconnect")

    provider = Qwen("offline-key", create_budget(), lambda event, **fields: events.append((event, fields)),
                    httpx.MockTransport(disconnect))
    try:
        with pytest.raises(httpx.RemoteProtocolError):
            provider.client.post(BASE_URL + "/chat/completions", json={
                "model": MODEL, "enable_thinking": False, "max_tokens": 32, "messages": [],
            })
    finally:
        provider.client.close()
    name, fields = events[-1]
    assert name == "model_request_failed"
    assert fields["transport_error_kind"] == "remote_protocol_error"
    assert fields["transport_phase"] == "http11.receive_response_headers.started"
    assert fields["http_status"] is None and provider.budget.requests == 1


def test_basic_check_sends_at_most_one_request_to_beijing_workspace():
    workspace = "llm-demo123"
    seen = []

    def respond(request):
        seen.append(str(request.url))
        assert json.loads(request.content)["max_tokens"] == 32
        return httpx.Response(200, json={
            "id": "check", "object": "chat.completion", "created": 1, "model": MODEL,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13},
        })

    with pytest.raises(ValueError):
        workspace_base_url("example.com/path")
    provider = Qwen("offline-key", create_budget(1, basic_only=True), lambda *a, **k: None,
                    httpx.MockTransport(respond), workspace_id=workspace)
    try:
        check_basic(provider)
        with pytest.raises(BudgetExceeded):
            check_basic(provider)
    finally:
        provider.client.close()
    assert seen == ["https://llm-demo123.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions"]


def test_qwen_sdk_and_agent_workflow_over_mock_transport(tmp_path):
    records = [{**record, "id": pmid} for record, pmid in zip(retrieve("demo", ""), TASK_IDS, strict=True)]
    sequence = []
    active = None

    def tool(name, args):
        return {"tool_calls": [{"id": f"call-{len(sequence)}", "type": "function",
                               "function": {"name": name, "arguments": json.dumps(args)}}], "content": None}

    def mock(request):
        nonlocal active
        body = json.loads(request.content)
        assert str(request.url) == BASE_URL + "/chat/completions"
        assert body["model"] == MODEL and body["enable_thinking"] is False
        assert "thinking" not in body and body["stream"] is False
        assert "max_completion_tokens" not in body and body["max_tokens"] <= 1024
        sequence.append(body)
        last = body["messages"][-1]
        if len(sequence) == 1:
            reply = {"content": "OK"}
        elif len(sequence) == 2:
            reply = tool("add_one", {"number": 41})
        elif len(sequence) == 3:
            assert last["role"] == "tool" and last["content"] == "42"
            assert last["tool_call_id"] == "call-2"
            reply = {"content": "42"}
        elif last["role"] == "user":
            reply = tool("read_records", {})
        elif last["role"] == "tool" and body["messages"][-2]["tool_calls"][0]["function"]["name"] == "read_records":
            active = json.loads(last["content"])
            reply = tool("submit_decisions", {"rows": [
                {"record_id": row["id"], "decision": "include", "reason": "Synthetic fixture", "passage_indices": [0]}
                for row in active
            ]})
        else:
            reply = {"content": "Done"}
        return httpx.Response(200, json={"id": "mock", "object": "chat.completion", "created": 1,
            "model": MODEL, "choices": [{"index": 0, "message": {"role": "assistant", **reply},
            "finish_reason": "tool_calls" if reply.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}})

    budget = create_budget()
    traces = []
    provider = Qwen("synthetic-key", budget, lambda event, **kw: traces.append((event, kw)), httpx.MockTransport(mock))
    flow = Workflow(tmp_path / "runs.sqlite3")
    try:
        results = validate(provider, flow, tmp_path / "out", lambda event, **kw: traces.append((event, kw)),
                           fetch=lambda *a, **k: records)
    finally:
        provider.client.close()
    assert results["B_tool_round_trip"] == "passed"
    assert "failed_stage" not in results, results
    from app import create_app

    for task in ("D_single", "E_batch"):
        run_id = results[task]["run_id"]
        assert flow.get(run_id)["stage"] == "review"
        with create_app(tmp_path / "runs.sqlite3").test_client() as browser:
            response = browser.get(f"/runs/{run_id}")
            assert response.status_code == 200
            page = response.get_data(as_text=True)
            assert "qwen-plus" in page and "HTTP 200" in page and "100" in page
        assert any(event == "model_response_received" and values.get("run_id") == run_id
                   for event, values in traces)
        assert (tmp_path / "out" / f"{task}_TEST_REVIEW.csv").exists()
    assert len(sequence) == budget.requests == 9
    assert budget.report()["provider"] == "DashScope"
    assert "synthetic-key" not in repr(traces)
