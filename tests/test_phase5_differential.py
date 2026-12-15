import json
import sqlite3

import httpx
import pytest

from evidence.deepseek import BudgetExceeded, MODEL
from evidence.sources import DEMO_SCOPE, retrieve
from verification.phase2_diagnostic import capture_first, describe
from verification.phase5_differential import (
    RECEIPT, SHORT_CAP, budget_for_probes, build_probes, claim_once, preflight, receipt_used, run_probes,
)


@pytest.fixture(scope="module")
def wires():
    original = capture_first(retrieve("demo", "")[:1], DEMO_SCOPE, max_tokens=256)
    return original, build_probes(original)


def body(probe):
    return json.loads(probe.wire)


def test_requests_keep_the_original_two_tools_and_isolate_intermediate_choices(wires):
    original, probes = wires
    assert [probe.id for probe in probes] == [f"T{i}" for i in range(1, 11)]
    assert body(probes[0])["messages"] == [{"role": "user", "content": "Reply with OK."}]
    assert all("tools" not in body(probe) and "tool_choice" not in body(probe) for probe in probes[:2])
    assert all(not any(describe(probe.wire)["tool_schema_keywords"].values()) for probe in probes[:2])
    assert [body(probe)["tools"][0]["function"]["name"] for probe in probes[2:9]] == [
        "probe", "read_records", *["submit_decisions"] * 5,
    ]
    for probe in probes[2:9]:
        assert "tool_choice" not in body(probe) and len(body(probe)["tools"]) == 1
    assert all(body(probe)["messages"] == json.loads(original)["messages"] for probe in probes[1:])
    assert all(body(probe)["model"] == MODEL and body(probe)["thinking"] == {"type": "disabled"}
               and body(probe)["stream"] is False for probe in probes)
    assert probes[-1].wire == original and "tool_choice" not in body(probes[-1])


def test_final_pair_differs_only_in_tools(wires):
    original, probes = wires
    assert [probe.output_cap for probe in probes] == [28] * 8 + [256, 256]
    assert [body(probe)["max_tokens"] for probe in probes] == [28] * 8 + [256, 256]
    expected = json.loads(original)
    expected["tools"] = [tool for tool in expected["tools"] if tool["function"]["name"] == "submit_decisions"]
    assert body(probes[8]) == expected
    assert probes[9].wire == original


def tool_rows(probe):
    return body(probe)["tools"][0]["function"]["parameters"]["properties"]["rows"]["items"]


def test_all_schema_differences_are_exact(wires):
    original, probes = wires
    original_tools = json.loads(original)["tools"]
    assert body(probes[3])["tools"] == original_tools[:1]
    assert body(probes[8])["tools"] == original_tools[1:]
    base = tool_rows(probes[4])
    assert base["required"] == ["record_id", "decision", "reason", "passage_indices"]
    assert base["properties"]["decision"]["enum"] == ["include", "exclude", "uncertain"]
    for offset, keys in [(5, ("additionalProperties",)), (6, ("minLength", "maxLength")), (7, ("maxItems",))]:
        row = tool_rows(probes[offset])
        present = {key: val for child in (row, *row["properties"].values()) for key, val in child.items()
                   if key in {"additionalProperties", "minLength", "maxLength", "maxItems"}}
        assert set(present) == set(keys)
        for child in (row, *row["properties"].values()):
            for key in keys:
                child.pop(key, None)
        assert row == base


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("max_requests", 9, "request_count"), ("max_input", 4200, "input_tokens"),
    ("max_output", 735, "output_tokens"), ("max_cost_fen", 1, "cost_cny"),
])
def test_whole_plan_checks_all_cumulative_limits(wires, field, value, reason):
    budget = budget_for_probes()
    setattr(budget, field, value)
    with pytest.raises(BudgetExceeded, match=reason):
        preflight(wires[1], budget)


def test_complete_plan_fits_exactly_ten_and_uses_current_rate(wires):
    plan = preflight(wires[1])
    assert plan["request_limit"] == 10
    assert budget_for_probes().max_output == 768
    assert plan["reserved_output_tokens"] == 8 * SHORT_CAP + 2 * 256 == 736
    assert plan["reserved_input_tokens"] <= 70_000
    assert plan["reserved_cost_cny"] == (
        plan["reserved_input_tokens"] * 2400 + 736 * 9600
    ) / 1_000_000_000 < .5


@pytest.mark.parametrize("status", [401, 402, 429, 500, 503, 504])
def test_fatal_status_stops_without_retry(wires, status):
    calls = []

    def mocked(request):
        calls.append(request)
        return httpx.Response(status, json={"error": {"message": "request rejected"}})

    rows, events, cost = run_probes(wires[1], "mock-presence-only", inner=httpx.MockTransport(mocked))
    assert len(calls) == cost["request_count"] == 1
    assert rows[0]["http_status"] == status and all(row["status"] == "skipped" for row in rows[1:])


def test_400_continues_and_returned_tool_is_not_executed_or_logged_raw(wires):
    calls = []
    flag = "never-store-this-argument"

    def mocked(request):
        calls.append(request.read())
        if len(calls) == 1:
            return httpx.Response(400, json={"error": {"message": f"tools[1].function.parameters invalid schema {flag}"}})
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                {"function": {"name": "read_records", "arguments": json.dumps({"query": flag})}},
            ]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        })

    rows, events, cost = run_probes(wires[1], "mock-presence-only", inner=httpx.MockTransport(mocked))
    assert len(calls) == cost["request_count"] == len(rows) == 10
    assert rows[0]["http_status"] == 400 and rows[-1]["http_status"] == 200
    assert rows[0]["field_paths"] == ["tools[1].function.parameters"]
    assert rows[-1]["tool_argument_shapes"][0]["allowed_fields"] == ["query"]
    assert rows[-1]["tool_calls_executed"] == 0 and cost["tool_calls_executed"] == 0
    assert cost["known_input_tokens_subtotal"] == 90 and cost["input_tokens"] is None
    assert flag not in json.dumps([rows, events, cost])


def test_transport_failure_stops_and_does_not_create_http_status(wires):
    def mocked(request):
        raise httpx.ConnectError("synthetic detail")

    rows, events, cost = run_probes(wires[1], "mock-presence-only", inner=httpx.MockTransport(mocked))
    assert cost["request_count"] == 1 and rows[0]["status"] == "transport_error"
    assert rows[0]["http_status"] is None and all(row["status"] == "skipped" for row in rows[1:])
    assert "synthetic detail" not in json.dumps(events)


def test_one_shot_receipt_is_isolated_and_cannot_be_reused(tmp_path):
    historical = tmp_path / "history.sqlite3"
    with sqlite3.connect(historical) as db:
        db.execute("CREATE TABLE sample (value TEXT)")
        db.execute("INSERT INTO sample VALUES ('historical')")
    before = historical.read_bytes()
    receipt = tmp_path / "independent.sqlite3"
    assert not receipt_used(receipt) and not receipt.exists()
    claim_once(receipt)
    receipt_before = receipt.read_bytes()
    assert receipt_used(receipt) and receipt.read_bytes() == receipt_before
    with pytest.raises(SystemExit, match="已使用"):
        claim_once(receipt)
    with sqlite3.connect(receipt) as db:
        assert db.execute("SELECT name FROM receipts").fetchall() == [(RECEIPT,)]
    assert historical.read_bytes() == before
