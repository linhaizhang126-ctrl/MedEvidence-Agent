import json

import httpx
import pytest

from evidence.deepseek import BASE_URL, MODEL, Budget, BudgetExceeded, BudgetTransport, chat_model, model_client
from evidence.screening import DemoChatModel, screen
from evidence.sources import DEMO_SCOPE, retrieve
from evidence.trace import AgentTrace
from evidence.workflow import Workflow, WorkflowError


def request(path="/chat/completions", **changes):
    body = {"model": MODEL, "max_tokens": 1024, "thinking": {"type": "disabled"}, **changes}
    return httpx.Request("POST", BASE_URL + path, json=body)


def completion(message, *, usage=True):
    return {
        "id": "mock-completion", "created": 1, "object": "chat.completion", "model": MODEL,
        "choices": [{"index": 0, "message": {"role": "assistant", **message},
                     "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
        **({"usage": {"prompt_tokens": 250, "completion_tokens": 20,
                      "total_tokens": 270, "prompt_cache_hit_tokens": 30}} if usage else {}),
    }


def tool_message(name, call_id, arguments):
    return {"content": None, "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}},
    ]}


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("EVIDENCE_MODEL", MODEL)
    monkeypatch.setenv("OPENAI_BASE_URL", BASE_URL)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-test-key")


def test_deepseek_configuration(configured, monkeypatch):
    with model_client(Budget(), lambda *args, **kwargs: None) as client:
        model = chat_model(client)
        assert model.model_name == MODEL
        assert model.openai_api_base == BASE_URL
        assert model.max_retries == 0
        assert model.extra_body == {"thinking": {"type": "disabled"}, "max_tokens": 1024}
        assert model.use_responses_api is False and model.streaming is False
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValueError, match="缺少"):
        model_client(Budget(), lambda *args, **kwargs: None)


@pytest.mark.parametrize(("field", "value"), [("EVIDENCE_MODEL", "deepseek-v4-pro"),
                                              ("OPENAI_BASE_URL", "https://other.example")])
def test_wrong_provider_configuration_is_rejected(configured, monkeypatch, field, value):
    monkeypatch.setenv(field, value)
    with pytest.raises(ValueError):
        model_client(Budget(), lambda *args, **kwargs: None)


def test_chat_completions_protocol_through_openai_sdk_and_real_graph(configured, tmp_path):
    flow = Workflow(tmp_path / "trace.sqlite3")
    run_id = flow.create("demo")
    trace = AgentTrace(flow, run_id)
    records = retrieve("demo", "")[:1]
    sent = []
    decision = {"record_id": "DEMO-01", "decision": "include", "reason": "test fixture", "passage_indices": [0]}
    replies = [
        tool_message("read_records", "call_read", {}),
        tool_message("submit_decisions", "call_submit", {"rows": [decision]}),
        {"content": "done"},
    ]

    def exchange(req):
        sent.append(json.loads(req.content))
        return httpx.Response(200, json=completion(replies.pop(0)))

    budget = Budget()
    transport = BudgetTransport(budget, trace.emit, httpx.MockTransport(exchange))
    with httpx.Client(transport=transport) as client:
        row, = screen(records, DEMO_SCOPE, chat_model(client), trace=trace.emit)
    assert row["evidence"] == records[0]["passages"][:1]
    assert len(sent) == budget.requests == 3
    assert all(body["thinking"] == {"type": "disabled"} and body["max_tokens"] == 1024 for body in sent)
    assert {tool["function"]["name"] for tool in sent[0]["tools"]} == {"read_records", "submit_decisions"}
    assert not any("reasoning_effort" in body for body in sent)
    for call_id, body in zip(["call_read", "call_submit"], sent[1:], strict=True):
        assert any(msg["role"] == "tool" and msg["tool_call_id"] == call_id for msg in body["messages"])
    assert budget.report()["input_tokens"] == 750 and budget.report()["cache_hit_tokens"] == 90
    assert {event["tool"] for event in trace.events() if event["event"] == "tool_execution_completed"} == {
        "read_records", "submit_decisions",
    }
    assert all("tool_call_id" not in event or event["tool_call_id"] not in {"call_read", "call_submit"}
               for event in trace.events())


@pytest.mark.parametrize(("limits", "rule"), [
    ({"max_requests": 0}, "request_count"), ({"max_input": 4096}, "input_tokens"),
    ({"max_output": 100}, "output_tokens"), ({"max_cost_fen": 0}, "cost_cny"),
])
def test_budget_blocks_before_network(limits, rule):
    def uncalled(_):
        pytest.fail("blocked requests must not reach transport")

    budget = Budget(**limits)
    transport = BudgetTransport(budget, lambda *args, **kwargs: None, httpx.MockTransport(uncalled))
    with pytest.raises(BudgetExceeded, match=rule):
        transport.handle_request(request())
    assert budget.requests == 0 and budget.report()["budget_limit_reached"]


@pytest.mark.parametrize("bad_request", [request(max_tokens=1025), request(thinking={"type": "enabled"}),
                                          request(path="/responses"), request(stream=True)])
def test_budget_rejects_wrong_payload_or_endpoint(bad_request):
    transport = BudgetTransport(Budget(), lambda *args, **kwargs: None, httpx.MockTransport(lambda r: pytest.fail()))
    with pytest.raises(BudgetExceeded, match="request_contract"):
        transport.handle_request(bad_request)


@pytest.mark.parametrize("outcome", [401, 429, "timeout", "invalid", "missing_usage"])
def test_failed_or_unaccountable_attempt_counts_and_blocks_further_requests(configured, outcome):
    def upstream(req):
        if outcome == "timeout":
            raise httpx.ReadTimeout("dummy detail", request=req)
        if isinstance(outcome, int):
            return httpx.Response(outcome, json={"error": {"message": "dummy detail"}})
        if outcome == "invalid":
            return httpx.Response(200, content=b"not JSON")
        return httpx.Response(200, json=completion({"content": "ok"}, usage=False))

    budget = Budget()
    transport = BudgetTransport(budget, lambda *args, **kwargs: None, httpx.MockTransport(upstream))
    with httpx.Client(transport=transport) as client:
        model = chat_model(client)
        if outcome in (401, 429, "timeout", "invalid"):
            with pytest.raises(Exception):
                model.invoke("test")
        else:
            assert model.invoke("test").content == "ok"
        assert budget.requests == 1  # SDK retries disabled
        assert budget.report()["input_tokens"] is None and not budget.report()["usage_complete"]
        with pytest.raises(BudgetExceeded, match="previous_request_unsettled"):
            transport.handle_request(request())


def test_trace_isolated_and_never_copies_private_arguments(tmp_path):
    flow = Workflow(tmp_path / "isolation.sqlite3")
    a, b = flow.create("demo"), flow.create("demo")
    one, two = AgentTrace(flow, a), AgentTrace(flow, b)
    one.emit("tool_call_requested", tool="secret-unauthorized-name", tool_call_id="private-id",
             authorization="private-value", arguments={"patient": "private-value"}, row_count=1)
    two.emit("run_started", mode="demo")
    assert len(one.events()) == len(two.events()) == 1
    assert "private" not in json.dumps(one.events())
    assert one.events()[0]["tool"] == "unapproved_tool" and one.events()[0]["row_count"] == 1


def test_http_400_records_safe_error_category_without_provider_message(tmp_path):
    workflow = Workflow(tmp_path / "provider-trace.sqlite3")
    trace = AgentTrace(workflow, workflow.create("demo"))
    budget = Budget()
    transport = BudgetTransport(budget, trace.emit, httpx.MockTransport(
        lambda req: httpx.Response(400, json={"error": {
            "type": "invalid_request_error", "code": "unexpected-secret-like-code", "param": "tools",
            "message": "Tool function schema: private-provider-message",
        }}),
    ))
    assert transport.handle_request(request()).status_code == 400
    event = trace.events()[-1]
    assert event["http_status"] == 400 and event["provider_error_category"] == "tool_definition"
    assert event["provider_error_type"] == "invalid_request_error" and event["provider_error_param"] == "tools"
    assert "private-provider-message" not in json.dumps(event) and "provider_error_code" not in event
    assert budget.requests == 1 and budget.halted and event["input_tokens"] is None


def test_failed_live_attempt_preserves_snapshot_and_web_cannot_bypass_budget(configured, tmp_path, monkeypatch):
    flow = Workflow(tmp_path / "failure.sqlite3")
    run_id = flow.create("live", "published query", DEMO_SCOPE)
    with pytest.raises(WorkflowError, match="有预算"):
        flow.execute(run_id)
    assert flow.get(run_id)["stage"] == "draft"
    budget = Budget()
    records = retrieve("demo", "")[:1]

    def offline_transport(budget, emit):
        guard = BudgetTransport(budget, emit, httpx.MockTransport(
            lambda req: httpx.Response(429, json={"error": {"message": "dummy detail"}}),
        ))
        return httpx.Client(transport=guard)

    monkeypatch.setattr("evidence.deepseek.model_client", offline_transport)
    with pytest.raises(WorkflowError, match="保留检索结果"):
        flow.execute(run_id, budget=budget, snapshot=records)
    run = flow.get(run_id)
    assert run["stage"] == "retrieved" and run["records"] == records and run["rows"] == []
    assert budget.requests == 1 and "dummy detail" not in json.dumps(AgentTrace(flow, run_id).events())


def test_demo_still_needs_no_model_env(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    flow = Workflow(tmp_path / "demo.sqlite3")
    run_id = flow.create("demo")
    run = flow.execute(run_id)
    assert run["stage"] == "review" and isinstance(DemoChatModel(), DemoChatModel)
    events = AgentTrace(flow, run_id).events()
    assert not any(event["event"] == "model_request_started" for event in events)
