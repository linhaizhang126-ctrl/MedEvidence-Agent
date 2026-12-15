"""Ten fixed DeepSeek probes. Offline capture by default; live is a separate one-shot entry."""

import argparse
import csv
import json
import os
import sqlite3
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256

import httpx

from evidence.deepseek import BASE_URL, MODEL, USD_PEAK_PRICE_URL, USD_PEAK_RESERVE_RATES, Budget, BudgetExceeded, BudgetTransport
from verification.phase2_check import ROOT, write_json, write_trace
from verification.phase2_diagnostic import URL, _snapshot, capture_first, describe, summarize_response, validate_wire

OUTPUT = ROOT / "verification" / "phase5"
RECEIPT = "phase5-deepseek-differential-once"
TASKS = {
    "T1": "最小无工具", "T2": "原消息无工具", "T3": "probe 单工具", "T4": "原 read_records",
    "T5": "submit 基础结构", "T6": "additionalProperties", "T7": "字符串长度",
    "T8": "数组长度", "T9": "完整 submit", "T10": "原始完整请求",
}
STOP_STATUS = {401: "authentication", 402: "billing_or_quota", 429: "rate_limit",
               500: "server_error", 503: "service_unavailable", 504: "gateway_timeout"}
SHORT_CAP = 28


@dataclass(frozen=True)
class Probe:
    id: str
    wire: bytes
    output_cap: int

    @property
    def input_estimate(self):
        return len(self.wire) + 4096


def budget_for_probes():
    return Budget(max_requests=10, max_input=70_000, max_output=768, max_cost_fen=50,
                  rates=USD_PEAK_RESERVE_RATES, price_source=USD_PEAK_PRICE_URL)


def build_probes(original_wire):
    validate_wire(original_wire)
    original = json.loads(original_wire)
    by_name = {tool["function"]["name"]: tool for tool in original["tools"]}
    read, full = by_name["read_records"], by_name["submit_decisions"]

    def variant(keep):
        tool = deepcopy(full)
        row = tool["function"]["parameters"]["properties"]["rows"]["items"]
        assert row["additionalProperties"] is False
        assert row["properties"]["reason"]["minLength"] == 1
        assert row["properties"]["reason"]["maxLength"] == 240
        assert row["properties"]["passage_indices"]["maxItems"] == 6
        for target, keys, category in [
            (row, ("additionalProperties",), "extra"),
            (row["properties"]["reason"], ("minLength", "maxLength"), "string"),
            (row["properties"]["passage_indices"], ("maxItems",), "array"),
        ]:
            if keep != category:
                for key in keys:
                    del target[key]
        return tool

    common = {name: original[name] for name in ("model", "thinking", "stream", "messages")}
    common["max_tokens"] = SHORT_CAP
    simple_messages = [{"role": "user", "content": "Reply with OK."}]
    probe_tool = {"type": "function", "function": {
        "name": "probe", "description": "A simple diagnostic function.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    }}
    tools = (probe_tool, read, variant(None), variant("extra"), variant("string"), variant("array"))
    bodies = [{**common, "messages": simple_messages}, common]
    bodies.extend({**common, "tools": [tool]} for tool in tools)
    bodies.append({**original, "tools": [full]})
    probes = [
        Probe(f"T{index}", json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode(), body["max_tokens"])
        for index, body in enumerate(bodies, 1)
    ]
    probes.append(Probe("T10", original_wire, 256))
    return probes


def preflight(probes, budget=None):
    budget = budget if budget is not None else budget_for_probes()
    if [probe.id for probe in probes] != list(TASKS):
        raise ValueError("实验清单顺序不正确。")
    for probe in probes:
        budget.reserve(probe.input_estimate, probe.output_cap)
    return {"request_limit": budget.requests, "reserved_input_tokens": budget.reserved_input,
            "reserved_output_tokens": budget.reserved_output, "reserved_cost_cny": budget.reserved_cost_cny}


def returned_argument_shapes(response):
    keys = {"query", "rows", "record_id", "decision", "reason", "passage_indices"}

    def shape(value):
        if isinstance(value, dict):
            return {"type": "object", "allowed_fields": sorted(keys.intersection(value)),
                    "other_field_count": len(value.keys() - keys)}
        if isinstance(value, list):
            return {"type": "array", "count": len(value)}
        return {"type": type(value).__name__}

    try:
        calls = response.json()["choices"][0]["message"].get("tool_calls") or []
    except (ValueError, AttributeError, LookupError, TypeError, RecursionError):
        return []
    result = []
    for call in calls[:16] if isinstance(calls, list) else []:
        function = call.get("function") if isinstance(call, dict) else None
        arguments = function.get("arguments") if isinstance(function, dict) else None
        if isinstance(arguments, str) and len(arguments) <= 8192:
            try:
                result.append(shape(json.loads(arguments)))
            except (ValueError, RecursionError):
                result.append({"type": "invalid_json"})
        else:
            result.append({"type": "unknown"})
    return result


def run_probes(probes, secret, *, inner=None, checkpoint=None, budget=None):
    budget = budget if budget is not None else budget_for_probes()
    rows, events = [], []
    active = None

    def emit(event, **fields):
        events.append({"probe": active, "event": event, "time": datetime.now(timezone.utc).isoformat(),
                       **{key: value.__name__ if isinstance(value, type) else value for key, value in fields.items()}})

    transport = BudgetTransport(budget, emit, inner, secret=secret, continue_on_400=True)
    stopped = None
    with httpx.Client(transport=transport, timeout=30, follow_redirects=False, trust_env=False) as client:
        for probe in probes:
            active = probe.id
            if stopped:
                rows.append({"probe": active, "description": TASKS[active], "status": "skipped", "stop_reason": stopped})
                continue
            emit("probe_preflight", input_estimate=probe.input_estimate, output_cap=probe.output_cap,
                 requests_before=budget.requests, reserved_before_cny=budget.reserved_cost_cny)
            row = {"probe": active, "description": TASKS[active], "status": "started"}
            try:
                response = client.post(URL, content=probe.wire, headers={
                    "Authorization": f"Bearer {secret}", "Content-Type": "application/json",
                })
                status = response.status_code
                row.update(summarize_response(response, secret), status="accepted" if status == 200 else "http_error")
                event = next(event for event in reversed(events) if event["event"] == "model_response_received")
                row.update({key: event[key] for key in ("duration_ms", "input_tokens", "output_tokens",
                           "total_tokens", "cache_hit_tokens")})
                row["cumulative_estimated_cost_cny"] = event["estimated_cost_cny"]
                if row["input_tokens"] is not None and row["output_tokens"] is not None:
                    cache_hit = row["cache_hit_tokens"] or 0
                    miss_rate, hit_rate, output_rate = budget.rates
                    row["estimated_cost_cny"] = ((row["input_tokens"] - cache_hit) * miss_rate + cache_hit * hit_rate
                                                 + row["output_tokens"] * output_rate) / 1_000_000_000
                if status == 200:
                    row["tool_argument_shapes"] = returned_argument_shapes(response)
                if status not in {200, 400}:
                    stopped = STOP_STATUS.get(status, "other_http_error")
                elif budget.halted:
                    stopped = "usage_unavailable_or_exceeded_reservation"
            except BudgetExceeded:
                stopped = budget.limit_rule
                row.update(status="budget_blocked", stop_reason=stopped)
            except httpx.TransportError as error:
                stopped = "transport_error"
                row.update(status="transport_error", error_type=type(error).__name__, stop_reason=stopped)
                failure = next((event for event in reversed(events) if event["event"] == "model_request_failed"
                                and event["probe"] == active), {})
                row.update({key: failure[key] for key in ("http_status", "duration_ms", "transport_error_kind",
                            "response_headers", "request_id") if key in failure})
            row.update(reserved_after_cny=budget.reserved_cost_cny, tool_calls_executed=0)
            rows.append(row)
            if checkpoint:
                checkpoint(rows, events, report_cost(budget, stopped))
    return rows, events, report_cost(budget, stopped)


def report_cost(budget, stop):
    report = budget.report()
    report["known_usage_sample_count"] = sum(row["input_tokens"] is not None and row["output_tokens"] is not None
                                             for row in budget.usage)
    report["known_input_tokens_subtotal"] = sum(row["input_tokens"] or 0 for row in budget.usage)
    report["known_output_tokens_subtotal"] = sum(row["output_tokens"] or 0 for row in budget.usage)
    return {**report, "reserved_input_tokens": budget.reserved_input, "reserved_output_tokens": budget.reserved_output,
            "stop_reason": stop, "usd_peak_per_million": {"uncached": 0.30, "cache_hit": 0.006, "output": 1.20},
            "reserve_cny_per_usd": 8, "tool_calls_executed": 0}


def save_results(rows, events, cost):
    normalized = []
    for row in rows:
        normalized.append({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                           for key, value in row.items()})
    columns = list(dict.fromkeys(key for row in normalized for key in row))
    with (OUTPUT / "DIFFERENTIAL_RESULTS.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows(normalized)
    write_trace(OUTPUT / "DIFFERENTIAL_TRACE.jsonl", events)
    write_json(OUTPUT / "DIFFERENTIAL_COST.json", cost)


def claim_once(path):
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS receipts (name TEXT PRIMARY KEY)")
            db.execute("INSERT INTO receipts VALUES (?)", (RECEIPT,))
    except sqlite3.IntegrityError:
        raise SystemExit("第五阶段独立回执已使用。") from None
    finally:
        db.close()


def receipt_used(path):
    if not path.exists():
        return False
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return db.execute("SELECT 1 FROM receipts WHERE name = ?", (RECEIPT,)).fetchone() is not None
    finally:
        db.close()


def main(live):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    receipt = OUTPUT / "phase5-receipts.sqlite3"
    used = receipt_used(receipt)
    if live:
        if used:
            raise SystemExit("第五阶段独立回执已使用。")
        secret = os.getenv("OPENAI_API_KEY", "").strip()
        if not secret or os.getenv("EVIDENCE_MODEL", "").strip() != MODEL or (
                os.getenv("OPENAI_BASE_URL", "").strip().rstrip("/") != BASE_URL):
            raise SystemExit("缺少本机临时密钥或 DeepSeek 官方模型配置。")
    probes = build_probes(capture_first(*_snapshot(), max_tokens=256))
    reserve = preflight(probes)
    write_json(OUTPUT / "REQUEST_PLAN_V6_REDACTED.json", [
        {"probe": probe.id, "description": TASKS[probe.id], **describe(probe.wire)} for probe in probes
    ])
    print(json.dumps({"planned": reserve, "live": live, "receipt_used": used, "probes": [
        {"id": probe.id, "description": TASKS[probe.id], "output_cap": probe.output_cap} for probe in probes
    ]}, ensure_ascii=False))
    if live:
        claim_once(receipt)
        rows, events, cost = run_probes(probes, secret, checkpoint=save_results)
        save_results(rows, events, cost)
        print(json.dumps({"results": rows, "cost": cost}, ensure_ascii=False, indent=2))
    elif not (OUTPUT / "DIFFERENTIAL_COST.json").exists():
        save_results(
            [{"probe": probe.id, "description": TASKS[probe.id], "status": "not_sent", "http_status": None}
             for probe in probes],
            [{"event": "not_sent", "mode": "offline_preflight", "reason": "live_not_executed"}],
            {**report_cost(budget_for_probes(), None), "planned": reserve, "status": "not_sent",
             "input_tokens": None, "output_tokens": None, "total_tokens": None, "estimated_cost_cny": None},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "live"))
    main(parser.parse_args().mode == "live")
