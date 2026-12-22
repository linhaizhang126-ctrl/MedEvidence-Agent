"""Read-only local metrics from authorized task state and captured spans."""

from collections import Counter
from contextlib import closing
import json
import math
import sqlite3
from statistics import mean

from . import telemetry as otel


def latency(values):
    observed = sorted(values)
    if not observed:
        return {"n": 0, "mean_ms": None, "p95_ms": None}
    return {"n": len(observed), "mean_ms": round(mean(observed), 3),
            "p95_ms": round(observed[math.ceil(0.95 * len(observed)) - 1], 3)}


def rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def cost_summary(db_path):
    if not db_path.is_file():
        return None
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        count, known_rows, known, unsettled, reserved = db.execute(
            """SELECT count(*), count(estimate), sum(estimate), count(*)-count(estimate),
                      sum(CASE WHEN estimate IS NULL THEN reserve END) FROM requests"""
        ).fetchone()
    return {"requests": count, "usage_priced_requests": known_rows,
            "usage_priced_cny": known / 1e9 if known is not None else None,
            "unknown_requests": unsettled, "unsettled_cny": reserved / 1e9 if reserved is not None else 0,
            "invoice_cny": None}


def metrics(jobs, spans):
    states = Counter(job["state"] for job in jobs)
    terminal_for_auto = sum(job["state"] in {"review", "complete", "failed"} for job in jobs)
    handled = sum(job["processed"] for job in jobs)
    failed_rows = sum(job["referred"] for job in jobs)
    chosen = [row for row in spans if row["name"] == "gen_ai.chat"]
    tools = [row for row in spans if row["name"] == "tool.call"]
    tool_failures = sum(row["status"] == "ERROR" for row in tools)
    tokens = {}
    for kind in ("input_tokens", "output_tokens"):
        field = f"gen_ai.usage.{kind}"
        values = [row["attrs"][field] for row in chosen if field in row["attrs"]]
        tokens[kind] = {"total_known": sum(values) if values else None,
                        "known_calls": len(values), "unknown_calls": len(chosen) - len(values)}
    return {"tasks": len(jobs), "states": dict(states),
            "automatic_success": rate(states["review"] + states["complete"], terminal_for_auto),
            "human_complete": rate(states["complete"], states["review"] + states["complete"]),
            "papers_processed": handled, "paper_failure": rate(failed_rows, handled),
            "queue_wait": latency([(job["started"] - job["created"]) * 1000 for job in jobs if job["started"] is not None]),
            "span_sample": len(spans), "model_calls_observed": len(chosen) if spans else None,
            "synthetic_model_calls_observed": sum(row["attrs"].get("gen_ai.provider.name") == "synthetic" for row in chosen)
            if spans else None,
            "tool_calls_observed": len(tools) if spans else None, "tool_failure": rate(tool_failures, len(tools)),
            "model_latency": latency([(r["end_ns"] - r["start_ns"]) / 1e6 for r in chosen]),
            "tool_latency": latency([(r["end_ns"] - r["start_ns"]) / 1e6 for r in tools]),
            "tokens": tokens, "faults": dict(Counter(r["attrs"]["fault.category"] for r in spans
                                                     if "fault.category" in r["attrs"]))}


def overview(flow, run_ids=None):
    scope = " WHERE j.run_id IN (SELECT value FROM json_each(?))" if run_ids is not None else ""
    with flow.connection() as db:
        jobs = [dict(row) for row in db.execute(
            """SELECT j.run_id,j.state,j.started,j.created,json_array_length(r.payload,'$.rows') processed,
               (SELECT count(*) FROM json_each(r.payload,'$.rows') WHERE json_extract(value,'$.ai_status')='failed')
               AS referred FROM execution_jobs j JOIN runs r ON r.id=j.run_id""" + scope,
            (json.dumps(run_ids),) if scope else (),
        )]
    spans = otel.query(ids=[job["run_id"] for job in jobs], limit=10000)
    from evaluation.v2_transport import DB

    return {"metrics": metrics(jobs, spans), "ledger_historical": cost_summary(DB) if run_ids is None else None,
            "capture": "latest 10000 authorized task spans; instrumentation opt-in"}
