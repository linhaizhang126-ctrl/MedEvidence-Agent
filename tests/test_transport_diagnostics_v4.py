import json
import socket

import httpx
import pytest

from evidence.deepseek import BASE_URL, MODEL, Budget, BudgetTransport, chat_model
from evidence.http_diagnostics import BODY_LIMIT
from evidence.screening import screen
from evidence.sources import DEMO_SCOPE, retrieve
from evidence.trace import AgentTrace
from evidence.workflow import Workflow
from verification.phase2_diagnostic import summarize_response

URL = BASE_URL + "/chat/completions"
SECRET = "v4-synthetic-sensitive-value"
PRIVATE = "unrelated-private-echo"
ORIGIN = {
    "server": "mock-edge/1.0", "via": "1.1 test-gateway", "cf-ray": "abc123-PEK",
    "x-request-id": "mock-req-alpha", "request-id": "mock-req-beta", "x-ds-request-id": "mock-req-gamma",
    "x-envoy-upstream-service-time": "17",
}
PAYLOAD = {"model": MODEL, "thinking": {"type": "disabled"}, "stream": False, "max_tokens": 256,
           "messages": [{"role": "user", "content": "synthetic only"}]}
FIELD = "tools[1].function.parameters"
STANDARD = {"error": {"type": "invalid_request_error", "code": "invalid_parameter",
                      "param": FIELD, "message": f"{FIELD}: invalid schema {SECRET} {PRIVATE}"}}


def encoded(value):
    return json.dumps(value).encode()


@pytest.mark.parametrize(("status", "media", "body", "kind", "envelope", "hint"), [
    (400, "application/json", encoded(STANDARD), "provider_json_error", "error_object", "tool_definition"),
    (400, "application/problem+json", encoded({"detail": {"error": {"message": f"{FIELD}: invalid schema"}}}),
     "provider_json_error", "other_json_object", "tool_definition"),
    (400, "application/json", encoded(f"{FIELD}: invalid schema"), "provider_json_error", "json_string", "tool_definition"),
    (400, "application/json", encoded({"status": 400, "message": f"{FIELD}: invalid schema"}),
     "provider_json_error", "other_json_object", "tool_definition"),
    (400, "text/plain", f"{FIELD}: invalid schema\nAuthorization: Bearer {SECRET}".encode(),
     "provider_plain_text_error", "plain_text", "tool_definition"),
    (400, "text/html", f"<title>400 Bad Request {PRIVATE}</title><p>{SECRET}</p>".encode(),
     "provider_html_error", "html", "invalid_request_unspecified"),
    (400, "text/html", b"<html><title>Bad Gateway</title><h1>Cloudflare Error 502</h1><script>envoy</script></html>",
     "provider_html_error", "html", "invalid_request_unspecified"),
    (400, None, f"{FIELD}: invalid schema".encode(), "provider_plain_text_error", "plain_text", "tool_definition"),
    (400, "text/plain", b"", "empty_error_response", "empty", "invalid_request_unspecified"),
    (400, "application/x-example", b"\x00\x91\x92", "unknown_error_response", "unclassified", "invalid_request_unspecified"),
    (401, "application/json", encoded({"error": {"message": "request rejected", "type": "authentication_error"}}),
     "provider_json_error", "error_object", "authentication"),
    (402, "text/plain", b"Payment Required", "provider_plain_text_error", "plain_text", "billing_or_quota"),
    (429, "application/json", encoded({"error": "Too many requests"}), "provider_json_error", "other_json_object", "rate_limit"),
    (500, "text/plain", b"Internal Server Error", "provider_plain_text_error", "plain_text", "unknown"),
], ids=[
    "standard-json", "problem-json", "json-string", "json-no-error-object", "plaintext", "html",
    "html-gateway-marker", "missing-content-type", "empty", "unknown-content-type",
    "401", "402", "429", "500",
])
def test_response_classification_reaches_persistent_trace(tmp_path, status, media, body, kind, envelope, hint):
    workflow = Workflow(tmp_path / "trace.sqlite3")
    trace = AgentTrace(workflow, workflow.create("demo"))
    # Explicitly declare Content-Length, including zero. HTTPX does not add it for every empty response.
    headers = {**ORIGIN, "content-length": str(len(body)), "authorization": f"Bearer {SECRET}",
               "set-cookie": f"session={PRIVATE}"}
    if media:
        headers["content-type"] = media + "; charset=utf-8"
    response = httpx.Response(status, headers=headers, content=body)
    budget = Budget()
    with httpx.Client(transport=BudgetTransport(budget, trace.emit, httpx.MockTransport(lambda _: response),
                                               secret=SECRET), trust_env=False) as client:
        received = client.post(URL, json=PAYLOAD)
        assert received is response and received.status_code == status
        assert received.read() == received.content == body
        direct = summarize_response(received, SECRET)
    event = trace.events()[-1]
    assert event["event"] == "model_response_received" and event["http_status"] == status
    assert event["response_media_type"] == media and event["response_body_bytes"] == len(body)
    assert event["http_error_classification"] == kind and event["error_envelope"] == envelope
    assert event["provider_error_category"] == hint
    assert direct["http_error_classification"] == kind and direct["error_envelope"] == envelope
    assert event["response_headers"] == {**ORIGIN, "content-length": str(len(body)),
                                         **({"content-type": media} if media else {})}
    assert event["request_id"] == ORIGIN["x-request-id"]
    assert all(secret not in json.dumps(trace.events()) for secret in (SECRET, PRIVATE, "set-cookie", "authorization"))
    assert budget.requests == 1 and budget.halted and not budget.report()["usage_complete"]
    assert event["input_tokens"] is None and event["output_tokens"] is None
    if body == encoded(STANDARD):
        assert event["error_param"] == FIELD and event["error_code"] == "invalid_parameter"
        assert event["error_type"] == "invalid_request_error"
        assert FIELD in event["field_paths"] and "invalid schema" in event["safe_error_message"]
    if "html" == envelope:
        assert event["html_title"]
    if b"Cloudflare" in body:
        assert "cloudflare" in event["html_gateway_markers"] and "envoy" not in event["html_gateway_markers"]
        assert "Error 502" in event["safe_error_message"]


class BrokenBody(httpx.SyncByteStream):
    def __init__(self, exception):
        self.exception = exception
        self.closed = False

    def __iter__(self):
        yield b"partial"
        raise self.exception

    def close(self):
        self.closed = True


@pytest.mark.parametrize("failure", ["dns_error", "connect_timeout", "response_read_error"])
def test_transport_failures_preserve_original_error_and_trace(tmp_path, failure):
    workflow = Workflow(tmp_path / "trace.sqlite3")
    trace = AgentTrace(workflow, workflow.create("demo"))
    types = {"dns_error": httpx.ConnectError, "connect_timeout": httpx.ConnectTimeout,
             "response_read_error": httpx.ReadError}
    error = types[failure](PRIVATE)
    stream = BrokenBody(error)

    def mock(req):
        if failure == "dns_error":
            raise error from socket.gaierror(PRIVATE)
        if failure == "connect_timeout":
            raise error
        return httpx.Response(400, headers={**ORIGIN, "content-type": "text/plain", "set-cookie": SECRET}, stream=stream)

    budget = Budget()
    with httpx.Client(transport=BudgetTransport(budget, trace.emit, httpx.MockTransport(mock)),
                      trust_env=False) as client, pytest.raises(types[failure]) as raised:
        client.post(URL, json=PAYLOAD)
    assert raised.value is error
    event = trace.events()[-1]
    assert event["event"] == "model_request_failed" and event["transport_error_kind"] == failure
    assert event["http_error_classification"] == "transport_error"
    assert event["error_type"] == type(error).__name__
    assert event["response_body_bytes"] is None and event["input_tokens"] is None
    if failure == "response_read_error":
        assert event["http_status"] == 400 and event["response_media_type"] == "text/plain"
        assert event["response_headers"]["via"] == ORIGIN["via"] and stream.closed
    else:
        assert event["http_status"] is None and event["response_media_type"] is None
        assert event["response_headers"] == {} and event["request_id"] is None
    assert PRIVATE not in json.dumps(event) and SECRET not in json.dumps(event)
    assert budget.requests == 1 and budget.halted and not budget.report()["usage_complete"]


def test_sdk_error_follows_persisted_response_from_the_actual_agent_path(tmp_path):
    workflow = Workflow(tmp_path / "trace.sqlite3")
    trace = AgentTrace(workflow, workflow.create("demo"))
    budget = Budget()

    def mock(req):
        return httpx.Response(400, headers={**ORIGIN, "content-type": "application/json"}, json=STANDARD)

    with httpx.Client(transport=BudgetTransport(budget, trace.emit, httpx.MockTransport(mock),
                                               secret=SECRET), trust_env=False) as client, pytest.raises(Exception) as error:
        screen(retrieve("demo", "")[:1], DEMO_SCOPE, chat_model(client, api_key=SECRET), trace=trace.emit)
    assert type(error.value).__name__ in {"BadRequestError", "OpenAIInvalidRequestError"}
    received, sdk_error = [event for event in trace.events()
                           if event["event"] in {"model_response_received", "agent_model_turn_failed"}]
    assert sdk_error["event_id"] > received["event_id"] and sdk_error["error_type"] == type(error.value).__name__
    assert received["http_status"] == 400 and received["error_param"] == FIELD
    assert received["request_id"] == ORIGIN["x-request-id"]
    assert PRIVATE not in json.dumps(trace.events()) and SECRET not in json.dumps(trace.events())
    assert budget.requests == 1 and budget.halted


def test_success_sdk_reads_original_json_and_budget_retains_usage(tmp_path):
    workflow = Workflow(tmp_path / "trace.sqlite3")
    trace = AgentTrace(workflow, workflow.create("demo"))
    budget = Budget()
    payload = {"id": "simulated", "created": 1, "object": "chat.completion", "model": MODEL,
               "choices": [{"index": 0, "message": {"role": "assistant", "content": "normal"},
                            "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 240, "completion_tokens": 18, "total_tokens": 258,
                         "prompt_cache_hit_tokens": 10}}
    with httpx.Client(transport=BudgetTransport(budget, trace.emit, httpx.MockTransport(
        lambda _: httpx.Response(200, json=payload),
    )), trust_env=False) as client:
        assert chat_model(client, api_key=SECRET).invoke("synthetic").content == "normal"
    event = trace.events()[-1]
    assert event["http_status"] == 200 and event["response_media_type"] == "application/json"
    assert event["request_id"] is None
    assert event["input_tokens"] == 240 and event["cache_hit_tokens"] == 10
    assert budget.requests == 1 and budget.report()["total_tokens"] == 258 and not budget.halted


def test_body_parse_limit_and_header_redaction_do_not_modify_response(tmp_path):
    workflow = Workflow(tmp_path / "trace.sqlite3")
    trace = AgentTrace(workflow, workflow.create("demo"))
    body = b"bad request " + b" " * BODY_LIMIT + b"tools[432].function.parameters: invalid schema"
    response = httpx.Response(400, headers={"content-type": "text/plain", "server": f"example {SECRET}",
                                           "via": "https://example.invalid/path", "x-request-id": SECRET,
                                           "cf-ray": "a!b"}, content=body)
    budget = Budget()
    with httpx.Client(transport=BudgetTransport(budget, trace.emit, httpx.MockTransport(lambda _: response),
                                               secret=SECRET), trust_env=False) as client:
        assert client.post(URL, json=PAYLOAD).content == body
    event = trace.events()[-1]
    assert event["response_body_bytes"] == len(body) and event["safe_error_message"] == "bad request"
    assert event["field_paths"] == [] and event["request_id"] is None
    assert event["response_headers"] == {"content-type": "text/plain", "content-length": str(len(body))}
