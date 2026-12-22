"""Local, per-run application events. Never pass prompts or raw tool payloads."""

import json
from datetime import datetime, timezone
from .http_diagnostics import filter_trace_diagnostics
from .telemetry import completed_tool, mark

FIELDS = frozenset({
    "stage", "mode", "model", "model_call", "tool", "tool_call_id", "status", "allowed",
    "validation", "row_count", "index_count", "duration_ms", "error_type", "http_status",
    "input_tokens", "output_tokens", "total_tokens", "cache_hit_tokens", "input_estimate",
    "output_limit", "estimated_cost_cny", "reserved_cost_cny", "budget_rule",
})
TOOLS = {"read_records", "submit_decisions"}


class AgentTrace:
    def __init__(self, workflow, run_id):
        self.workflow = workflow
        self.run_id = run_id

    def emit(self, event, **fields):
        mark(event)
        completed_tool(event, fields)
        safe = {}
        for key, value in fields.items():
            if key in FIELDS and (value is None or type(value) in {bool, int, float}):
                safe[key] = value
        for key in ("stage", "mode", "status", "validation", "budget_rule"):
            value = fields.get(key)
            if isinstance(value, str) and value.isascii() and value.replace("_", "").isalnum() and len(value) <= 40:
                safe[key] = value
        safe.update(filter_trace_diagnostics(fields))
        if "tool" in fields:
            safe["tool"] = fields["tool"] if fields["tool"] in TOOLS else "unapproved_tool"
        pmid = fields.get("pmid")
        if isinstance(pmid,str) and pmid.isascii() and pmid.isdigit() and len(pmid)<=12:
            safe["pmid"]=pmid
        if fields.get("model") in {"qwen-plus-2025-12-01","deepseek-flash", "qwen-plus", "demo", "configured_model"}:
            safe["model"] = fields["model"]
        identifier = fields.get("tool_call_id")
        if isinstance(identifier, str):
            # Stable across request/result events without storing a model-supplied string.
            from hashlib import sha256

            safe["tool_call_id"] = sha256(identifier.encode("utf-8")).hexdigest()[:24]
        error = fields.get("error_type")
        if isinstance(error, type) and issubclass(error, Exception):
            safe["error_type"] = error.__name__
        with self.workflow.connection() as db:
            db.execute(
                "INSERT INTO agent_trace(run_id, event, created, details) VALUES (?, ?, ?, ?)",
                (self.run_id, event, datetime.now(timezone.utc).isoformat(), json.dumps(safe)),
            )

    def events(self):
        with self.workflow.connection() as db:
            rows = db.execute(
                "SELECT id, event, created, details FROM agent_trace WHERE run_id = ? ORDER BY id",
                (self.run_id,),
            ).fetchall()
        return [
            {"event_id": row["id"], "run_id": self.run_id, "event": row["event"],
             "created": row["created"], **json.loads(row["details"])}
            for row in rows
        ]
