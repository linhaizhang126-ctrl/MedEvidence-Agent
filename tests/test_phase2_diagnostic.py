import json
import sqlite3

import httpx
import pytest

from evidence.deepseek import MODEL, BudgetExceeded, BudgetTransport
from evidence.sources import DEMO_SCOPE, retrieve
from evidence.workflow import Workflow
from verification.phase2_diagnostic import (
    OPTIONAL_FIELDS, RECEIPT, URL, capture_first, claim_receipt, describe, diagnostic_budget, receipt_exists,
    safe_error, send_once, validate_wire,
)


@pytest.fixture(scope="module")
def wire():
    return capture_first(retrieve("demo", "")[:1], DEMO_SCOPE, max_tokens=256)


def test_sdk_export_records_real_tool_definitions_without_message_text(wire):
    report = describe(wire)
    assert report["method"] == "POST" and report["url"] == URL
    assert report["body"]["model"] == MODEL and report["body"]["max_tokens"] == 256
    assert report["body"]["thinking"] == {"type": "disabled"}
    assert report["body"]["tools"] == json.loads(wire)["tools"]
    assert [entry["role"] for entry in report["body"]["messages"]] == ["system", "user"]
    assert all(entry["content"]["chars"] > 0 and entry["content"]["redacted"]
               for entry in report["body"]["messages"])
    assert DEMO_SCOPE not in json.dumps(report, ensure_ascii=False)
    assert "mock-transport-only" not in json.dumps(report)


def test_schema_is_nested_and_ordinary_with_server_side_validation_keywords(wire):
    keywords = describe(wire)["tool_schema_keywords"]
    body = json.loads(wire)
    assert body["tools"][0]["function"]["name"] in {"read_records", "submit_decisions"}
    for field in ("$defs", "$ref", "anyOf", "minItems", "strict"):
        assert keywords[field] == []
    for field in ("additionalProperties", "required", "enum", "minLength", "maxLength", "maxItems"):
        assert keywords[field]
    assert any(item["value"] is False and "items.additionalProperties" in item["path"]
               for item in keywords["additionalProperties"])
    assert any(set(item["value"]) == {"record_id", "decision", "reason", "passage_indices"}
               for item in keywords["required"])


def test_extra_and_unknown_fields_are_reported_or_refused(wire):
    assert describe(wire)["optional_fields"] == {field: "absent" for field in OPTIONAL_FIELDS}
    with pytest.raises(ValueError, match="协议"):
        validate_wire(json.dumps({**json.loads(wire), "unsupported_field": True}).encode())


def test_field_path_and_parse_reason_are_retained_without_raw_data():
    secret = "test-guard-secret"
    data = {"error": {
        "type": "invalid_request_error", "code": "invalid_parameter", "param": "messages[0].content",
        "message": ('messages[0].content: invalid type: map, expected a string at line 1 column 19.\n'
                    f'Authorization: Bearer {secret}\nrequest: {{"private":"private payload"}}'),
    }}
    report = safe_error(data, secret)
    assert report["error_type"] == "invalid_request_error" and report["error_code"] == "invalid_parameter"
    assert report["error_param"] == "messages[0].content"
    assert "messages[0].content" in report["field_paths"]
    assert "invalid type: map" in report["safe_error_message"]
    assert "expected a string" in report["safe_error_message"]
    assert len(report["safe_error_message"]) <= 500
    safe = json.dumps(report)
    assert all(value not in safe for value in (secret, "Authorization", "private payload"))
    dotted = safe_error({"error": {"message": "tools.1.function.parameters: invalid schema"}}, secret)
    assert dotted["field_paths"] == ["tools.1.function.parameters"]


def test_unknown_error_fields_and_secret_like_response_headers_are_redacted(wire):
    response = httpx.Response(400, headers={"x-request-id": "sk-" + "SYNTHETIC_FIXTURE_VALUE_013579",
                                          "request-id": "official-request-42"}, json={"error": {
        "type": "private-type", "code": "private-code", "param": "private-parameter",
        "message": "tools[1].function.parameters: invalid schema",
    }})
    with httpx.Client(transport=httpx.MockTransport(lambda req: response)) as client:
        report = send_once(wire, client, "test-guard-secret")
    assert report["request_id"] == "official-request-42" and report["http_status"] == 400
    assert report["field_paths"] == ["tools[1].function.parameters"]
    assert report["error_type"] is report["error_code"] is report["error_param"] is None
    assert "secret" not in json.dumps(report)


@pytest.mark.parametrize(("media", "body", "shape", "field"), [
    ("text/plain", b"messages[0].content: invalid type: map, expected a string", "plain_text", True),
    ("application/problem+json", b'{"detail":"messages[0].content: invalid format"}', "other_json_object", True),
    ("text/html", b"<title>Bad Request</title><p>untrusted text</p>", "html", False),
])
def test_nonstandard_error_response_retains_safe_metadata(wire, media, body, shape, field):
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(
        400, headers={"Content-Type": media}, content=body,
    ))) as client:
        report = send_once(wire, client, "test-guard-secret")
    assert report["error_envelope"] == shape and report["response_media_type"] == media
    assert report["response_body_bytes"] == len(body)
    assert ("messages[0].content" in report.get("field_paths", [])) is field
    assert "untrusted text" not in json.dumps(report)


def test_preflight_blocks_over_input_budget(wire):
    overview = validate_wire(wire)
    assert overview["input_estimate"] == len(wire) + 4096
    assert overview["output_limit"] == 256 and overview["reservation_cny"] < 0.05
    body = json.loads(wire)
    body["messages"][1]["content"] = "a" * 10_001
    with pytest.raises(BudgetExceeded, match="input_tokens"):
        validate_wire(json.dumps(body).encode())


def test_one_http_attempt_and_returned_tools_are_only_observed(wire):
    sent = []

    def network_stub(req):
        sent.append(req.read())
        return httpx.Response(200, json={
            "model": MODEL, "usage": {"prompt_tokens": 250, "completion_tokens": 12, "total_tokens": 262},
            "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                {"function": {"name": "read_records", "arguments": "{}"}},
            ]}}],
        })

    budget = diagnostic_budget()
    with httpx.Client(transport=BudgetTransport(budget, lambda *a, **k: None,
                                               httpx.MockTransport(network_stub))) as client:
        report = send_once(wire, client, "test-guard-secret")
        with pytest.raises(BudgetExceeded, match="request_count"):
            send_once(wire, client, "test-guard-secret")
    assert sent == [wire] and budget.requests == 1
    assert report["tool_calls_returned"] == 1 and report["tool_calls_executed"] == 0
    assert report["tool_names"] == ["read_records"] and report["finish_reason"] == "tool_calls"
    assert budget.report()["total_tokens"] == 262


def test_duplicate_receipt_retains_prior_record_and_original_demo_data(tmp_path):
    db = tmp_path / "local.sqlite3"
    workflow = Workflow(db)
    run_id = workflow.create("demo")
    result = workflow.execute(run_id)
    assert [row["decision"] for row in result["rows"]] == ["include", "exclude", "uncertain"]
    with workflow.connection() as connection:
        connection.execute("INSERT INTO validation_receipts(name) VALUES ('phase2-deepseek-once')")
    assert not receipt_exists(db)
    claim_receipt(db)
    assert receipt_exists(db)
    with pytest.raises(RuntimeError, match="已存在"):
        claim_receipt(db)
    with sqlite3.connect(db) as connection:
        assert {row[0] for row in connection.execute("SELECT name FROM validation_receipts")} == {
            "phase2-deepseek-once", RECEIPT,
        }
    assert workflow.get(run_id) == result
