"""Coarse, content-free failure categories for local telemetry and replay."""

import json
import sqlite3
from urllib.error import URLError

import httpx
from pydantic import ValidationError


CATEGORIES = frozenset({
    "input_rules", "model_judgment", "tool_selection", "tool_parameters", "json_parse",
    "schema_validation", "evidence_location", "network", "rate_limit", "database", "permission",
    "cost_unknown", "worker_interrupted", "execution_limit", "manual_analysis",
})


class StageFault(ValueError):
    def __init__(self, category, message):
        if category not in CATEGORIES:
            raise ValueError("unregistered attribution")
        self.category = category
        super().__init__(message)


def classify(error):
    if isinstance(error, StageFault):
        return error.category
    status = getattr(error, "status", getattr(error, "code", None))
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
    if status == 429:
        return "rate_limit"
    if status in {401, 403, 404} or type(error).__name__ == "ToolDenied":
        return "permission"
    if isinstance(error, json.JSONDecodeError):
        return "json_parse"
    if isinstance(error, ValidationError):
        return "json_parse" if any(item["type"] == "json_invalid" for item in error.errors()) else "schema_validation"
    if isinstance(error, sqlite3.Error):
        return "database"
    if isinstance(error, (httpx.TransportError, URLError, TimeoutError, ConnectionError)):
        return "network"
    if type(error).__name__ in {"LimitReached", "BudgetExceeded"}:
        return "execution_limit"
    if isinstance(error, ValueError):
        return "input_rules"
    return "manual_analysis"


def replay(spans):
    """Rebuild the observed sequence from metadata, without invoking workflow or transports."""
    spans = sorted(spans, key=lambda span: (span["start_ns"], span["span_id"]))
    ids = {span["span_id"] for span in spans}
    return [{"span_id": row["span_id"], "step": row["name"], "status": row["status"],
             "category": row["attrs"].get("fault.category"),
             "parent_in_capture": not row["parent_id"] or row["parent_id"] in ids}
            for row in spans]
