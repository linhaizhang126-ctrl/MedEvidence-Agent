"""Offline SDK capture and an independently approved, one-request diagnostic."""

import argparse
import json
import os
import sqlite3
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from time import perf_counter

import httpx

from evidence.deepseek import BASE_URL, MODEL, Budget, BudgetTransport, chat_model
from evidence.http_diagnostics import safe_error, summarize_http_response
from evidence.screening import SCREENING_TOOLS, screen
from verification.phase2_check import OUTPUT, ROOT, SNAPSHOT, SNAPSHOT_HASH, write_json, write_trace

RECEIPT = "phase2-deepseek-diagnostic-once"
URL = BASE_URL + "/chat/completions"
FIELDS = {"model", "stream", "messages", "tools", "thinking", "max_tokens"}
OPTIONAL_FIELDS = ("max_completion_tokens", "reasoning_effort", "parallel_tool_calls", "tool_choice",
                   "response_format", "stream_options", "temperature", "n", "strict")
SCHEMA_KEYWORDS = ("$defs", "$ref", "additionalProperties", "required", "enum", "anyOf",
                   "minLength", "maxLength", "minItems", "maxItems", "strict")
VERSIONS = ("deepagents", "langchain-openai", "openai", "langgraph")


def _snapshot():
    payload = SNAPSHOT.read_bytes()
    if sha256(payload).hexdigest() != SNAPSHOT_HASH.read_text().strip():
        raise RuntimeError("PubMed 快照指纹不匹配。")
    data = json.loads(payload)
    record, = [row for row in data["records"] if row["id"] == "34347008"]
    if len(record["passages"]) != 8 or data["tasks"]["A"] != ["34347008"]:
        raise RuntimeError("原任务 A 的文献快照不完整。")
    return [record], data["scope"]


def capture_first(records, scope, *, max_tokens):
    captured = []

    def mock(request):
        captured.append((request.method, str(request.url), request.read()))
        # Return terminal content, never a tool call. Only the first SDK request is needed.
        return httpx.Response(200, json={
            "id": "offline-capture", "created": 1, "object": "chat.completion", "model": MODEL,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "offline"},
                         "finish_reason": "stop"}],
        })

    with httpx.Client(transport=httpx.MockTransport(mock)) as client:
        try:
            screen(records, scope, chat_model(client, max_tokens=max_tokens, api_key="mock-transport-only"))
        except RuntimeError as error:
            if str(error) != "Agent 未提交完整且可定位的筛选结果。":
                raise
    method, url, body = captured[0] if len(captured) == 1 else (None, None, None)
    if method != "POST" or url != URL or body is None:
        raise RuntimeError("未能在模拟传输中唯一捕获原任务的首次请求。")
    return body


def schema_audit(body):
    found = {key: [] for key in SCHEMA_KEYWORDS}

    def visit(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                here = f"{path}.{key}"
                if key in found:
                    found[key].append({"path": here, "value": child})
                visit(child, here)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]")

    visit(body.get("tools", []), "tools")
    return found


def describe(raw):
    body = json.loads(raw)
    clean = {key: value for key, value in body.items() if key != "messages"}
    clean["messages"] = [
        {key: ({"type": "string", "chars": len(value), "utf8_bytes": len(value.encode()), "redacted": True}
               if key == "content" and isinstance(value, str) else
               {"type": type(value).__name__, "redacted": True} if key != "role" else value)
         for key, value in message.items()}
        for message in body["messages"]
    ]
    return {"method": "POST", "url": URL, "wire_bytes": len(raw),
            "wire_sha256": sha256(raw).hexdigest(), "top_level_fields": sorted(body),
            "body": clean, "optional_fields": {key: body[key] if key in body else "absent" for key in OPTIONAL_FIELDS},
            "tool_schema_keywords": schema_audit(body)}


def validate_wire(raw):
    body = json.loads(raw)
    valid = (
        set(body) == FIELDS and body["model"] == MODEL and body["stream"] is False
        and body["thinking"] == {"type": "disabled"} and type(body["max_tokens"]) is int and body["max_tokens"] == 256
        and [msg["role"] for msg in body["messages"]] == ["system", "user"]
        and all(set(msg) == {"role", "content"} and isinstance(msg["content"], str) and msg["content"]
                for msg in body["messages"])
        and len(body["tools"]) == 2
        and {tool["function"]["name"] for tool in body["tools"]} == SCREENING_TOOLS
        and all(tool["type"] == "function" and "strict" not in tool["function"] for tool in body["tools"])
    )
    if not valid:
        raise ValueError("待发请求偏离了已审计的协议约定。")
    estimate = len(raw) + 4096
    trial = diagnostic_budget()
    trial.reserve(estimate, 256)  # preflight; a separate budget counts actual sends
    return {"input_estimate": estimate, "output_limit": 256,
            "reservation_cny": trial.report()["reserved_cost_cny"]}


def diagnostic_budget():
    return Budget(max_requests=1, max_input=10000, max_output=256, max_cost_fen=5)


def summarize_response(response, secret):
    info = summarize_http_response(response, secret)
    if response.status_code != 200:
        return info
    try:
        parsed = response.json()
    except (ValueError, RecursionError):
        parsed = None
    data = parsed if isinstance(parsed, dict) else {}
    models = {MODEL, "DeepSeek-V4.1-Flash-1017", "deepseek-v4.1-flash-1017"}
    reported = data.get("model")
    choices = data.get("choices")
    first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    tools = message.get("tool_calls")
    tools = tools if isinstance(tools, list) else []
    names = [entry["function"].get("name") for entry in tools if isinstance(entry, dict)
             and isinstance(entry.get("function"), dict)]
    reason = first.get("finish_reason")
    return {**info, "response_model": reported if isinstance(reported, str) and reported in models else None,
            "finish_reason": reason if reason in ("stop", "length", "tool_calls", "content_filter") else None,
            "tool_calls_returned": len(tools),
            "tool_names": [name if isinstance(name, str) and name in SCREENING_TOOLS else "unknown_tool"
                           for name in names], "tool_calls_executed": 0}


def claim_receipt(database):
    if not database.is_file():
        raise RuntimeError("SQLite 不存在，停止单次诊断。")
    db = sqlite3.connect(database)
    try:
        with db:
            db.execute("INSERT INTO validation_receipts(name) VALUES (?)", (RECEIPT,))
    except sqlite3.IntegrityError as error:
        raise RuntimeError("单次诊断记录已存在，停止发送。") from error
    finally:
        db.close()


def receipt_exists(database):
    if not database.is_file():
        raise RuntimeError("SQLite 不存在，停止单次诊断。")
    db = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return db.execute("SELECT 1 FROM validation_receipts WHERE name = ?", (RECEIPT,)).fetchone() is not None
    finally:
        db.close()


def send_once(raw, client, secret):
    response = client.post(URL, content=raw, headers={"Authorization": f"Bearer {secret}",
                                                     "Content-Type": "application/json"})
    return summarize_response(response, secret)


def audit():
    records, scope = _snapshot()
    prior, candidate = (capture_first(records, scope, max_tokens=n) for n in (1024, 256))
    original_body = json.loads(prior)
    diagnostic_body = json.loads(candidate)
    original_body["max_tokens"] = 256
    if original_body != diagnostic_body:
        raise RuntimeError("模拟重建的候选请求存在输出限制以外的差异。")
    details = {"mode": "mock_transport_only", "real_requests": 0,
               "versions": {name: version(name) for name in VERSIONS},
               "task": "A", "pmid": "34347008", "original_reconstruction": describe(prior),
               "proposed_single_diagnostic": describe(candidate), "changed_fields": ["max_tokens"],
               "preflight": validate_wire(candidate)}
    write_json(OUTPUT / "REQUEST_BODY_DIAGNOSTIC.json", details)
    print(json.dumps({"versions": details["versions"], "original_bytes": len(prior),
                      "diagnostic_bytes": len(candidate), "fields": sorted(json.loads(candidate)),
                      "preflight": details["preflight"], "real_requests": 0}, ensure_ascii=False, indent=2))


def live(confirmed):
    if not confirmed:
        raise SystemExit("本次诊断需独立授权。")
    database = ROOT / "instance" / "runs.sqlite3"
    if receipt_exists(database):
        raise SystemExit("单次诊断记录已存在，停止发送。")
    secret = os.getenv("OPENAI_API_KEY", "").strip()
    if not secret or os.getenv("EVIDENCE_MODEL", "").strip() != MODEL or (
        os.getenv("OPENAI_BASE_URL", "").strip().rstrip("/") != BASE_URL
    ):
        raise SystemExit("请在同一 PowerShell 隐藏输入密钥并配置官方地址和模型。")
    raw = capture_first(*_snapshot(), max_tokens=256)
    preflight = validate_wire(raw)
    budget = diagnostic_budget()
    events = []

    def emit(event, **fields):
        events.append({"event": event, "time": datetime.now(timezone.utc).isoformat(),
                       **{key: value.__name__ if isinstance(value, type) else value for key, value in fields.items()}})
        write_trace(OUTPUT / "DIAGNOSTIC_TRACE.jsonl", events)

    claim_receipt(database)
    start = perf_counter()
    emit("diagnostic_started", mode="authorized_live", **preflight)
    info = {}
    try:
        with httpx.Client(transport=BudgetTransport(budget, emit, secret=secret), timeout=30,
                          follow_redirects=False, trust_env=False) as client:
            info = send_once(raw, client, secret)
    except Exception as error:
        info = {"transport_error_type": type(error).__name__}
    finally:
        info["duration_ms"] = int((perf_counter() - start) * 1000)
        emit("diagnostic_finished", **info)
        report = {**budget.report(), **info, "tool_calls_executed": 0}
        write_json(OUTPUT / "DIAGNOSTIC_COST.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    if info.get("http_status") != 200:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "live"))
    parser.add_argument("--confirm-single-diagnostic", action="store_true")
    options = parser.parse_args()
    if options.mode == "audit":
        audit()
    else:
        live(options.confirm_single_diagnostic)
