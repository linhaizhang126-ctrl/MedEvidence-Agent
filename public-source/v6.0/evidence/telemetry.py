"""Opt-in OpenTelemetry SDK with a local, allowlisted SQLite SpanExporter."""

from contextlib import closing, contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
import json
import os
from pathlib import Path
import re
import sqlite3
from time import time_ns

from .fault_attribution import CATEGORIES, classify

TASK = ContextVar("telemetry_task_id", default=None)
SCHEMA = """CREATE TABLE IF NOT EXISTS telemetry_spans (
    trace_id TEXT NOT NULL, span_id TEXT NOT NULL, parent_id TEXT,
    task_id TEXT, process_id INTEGER NOT NULL, name TEXT NOT NULL,
    start_ns INTEGER NOT NULL, end_ns INTEGER NOT NULL, status TEXT NOT NULL,
    attrs TEXT NOT NULL, events TEXT NOT NULL, links TEXT NOT NULL,
    PRIMARY KEY(trace_id, span_id)
);
CREATE INDEX IF NOT EXISTS telemetry_task ON telemetry_spans(task_id,start_ns);
"""
TASK_TABLE = """CREATE TABLE IF NOT EXISTS run_trace_context (
    run_id TEXT PRIMARY KEY REFERENCES runs(id), traceparent TEXT NOT NULL
)"""

ENUMS = {
    "http.method": {"GET", "POST"},
    "fault.category": CATEGORIES,
    "tool.name": {"read_records", "submit_decisions", "search_pubmed", "fetch_articles", "rank_articles", "verify_evidence", "unregistered"},
    "tool.result": {"ok", "denied", "invalid_input", "failed", "timeout", "passed", "rejected"},
    "gen_ai.operation.name": {"chat"},
    "gen_ai.provider.name": {"dashscope", "deepseek", "llama.cpp", "synthetic"},
    "gen_ai.request.model": {"qwen-plus-2025-12-01", "qwen-plus", "deepseek-flash",
                             "qwen2.5-1.5b-instruct-q4_k_m", "configured_local", "demo"},
    "queue.state": {"queued", "running", "pausing", "paused", "recoverable", "cancelling",
                    "cancelled", "failed", "review", "complete"},
}
COUNTS = {"http.status_code", "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens", "tool.duration_ms"}
EVENTS = {"queue.transition", "queue.recovered", "paper_started", "paper_completed", "paper_referred",
          "transport_allowed", "tool_permission_checked", "tool_execution_started",
          "tool_execution_completed", "tool_execution_failed", "decision_validation_failed",
          "run_started", "run_failed", "review_required", "evidence_validation_passed"}


def filtered(attrs):
    output = {}
    for key, value in (attrs or {}).items():
        if key in COUNTS and type(value) is int and value >= 0:
            output[key] = value
        elif key in ENUMS and isinstance(value, str) and value in ENUMS[key]:
            output[key] = value
        elif key == "task.id" and isinstance(value, str) and re.fullmatch(r"[a-f0-9]{32}", value):
            output[key] = value
    return output


def path():
    setting = os.getenv("EVIDENCE_OTEL_DB", "")
    if not setting:
        return None
    target = Path(setting).expanduser().resolve()
    if not target.name.endswith(".telemetry.sqlite3"):
        raise ValueError("EVIDENCE_OTEL_DB requires a dedicated *.telemetry.sqlite3 file")
    return target


@lru_cache(maxsize=4)
def build_sdk(database, batching):
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as conn:
        conn.executescript(SCHEMA)

    class LocalExporter(SpanExporter):
        def export(self, spans):
            try:
                with closing(sqlite3.connect(database, timeout=1)) as conn, conn:
                    for span in spans:
                        attrs = filtered(span.attributes)
                        events = [{"name": event.name, "time_ns": event.timestamp,
                                   "attrs": filtered(event.attributes)}
                                  for event in span.events if event.name in EVENTS]
                        conn.execute("INSERT OR REPLACE INTO telemetry_spans VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (
                            f"{span.context.trace_id:032x}", f"{span.context.span_id:016x}",
                            f"{span.parent.span_id:016x}" if span.parent else None,
                            attrs.get("task.id"), os.getpid(), span.name, span.start_time, span.end_time,
                            span.status.status_code.name, json.dumps(attrs), json.dumps(events),
                            json.dumps([{"trace_id": f"{link.context.trace_id:032x}",
                                          "span_id": f"{link.context.span_id:016x}"} for link in span.links]),
                        ))
            except sqlite3.Error:
                # Durable business checkpoints remain authoritative if telemetry export fails.
                return SpanExportResult.FAILURE
            return SpanExportResult.SUCCESS

    provider = TracerProvider()
    exporter = LocalExporter()
    processor = BatchSpanProcessor(exporter, schedule_delay_millis=1000, max_export_batch_size=64) if batching else (
        SimpleSpanProcessor(exporter)
    )
    provider.add_span_processor(processor)
    return trace, provider.get_tracer("medevidence.v5_3"), TraceContextTextMapPropagator(), provider


def sdk(database):
    return build_sdk(database, os.getenv("EVIDENCE_OTEL_BATCH") == "1")[:3]


def flush():
    database = path()
    return database is None or build_sdk(database, os.getenv("EVIDENCE_OTEL_BATCH") == "1")[3].force_flush()


def start_options(trace, prop, traceparent, nested_task=False):
    if not traceparent:
        return {}
    context = prop.extract({"traceparent": traceparent})
    parent = trace.get_current_span(context).get_span_context()
    if not parent.is_valid:
        return {}
    current = trace.get_current_span().get_span_context()
    if current.is_valid and current.trace_id == parent.trace_id and nested_task:
        return {}
    return {"context": context, "links": [trace.Link(current)]
            if current.is_valid and current.trace_id != parent.trace_id else []}


@contextmanager
def span(name, *, task_id=None, traceparent=None, attrs=None):
    database = path()
    if database is None:
        yield None
        return
    trace, tracer, prop = sdk(database)
    enclosing_task = TASK.get()
    task_id = task_id or enclosing_task
    attributes = filtered({**(attrs or {}), "task.id": task_id})
    task_marker = TASK.set(task_id)
    try:
        with tracer.start_as_current_span(name, attributes=attributes, record_exception=False,
                                          set_status_on_exception=False,
                                          **start_options(trace, prop, traceparent,
                                                          bool(task_id and task_id == enclosing_task))) as active:
            try:
                yield active
            except Exception as error:
                if active.status.status_code != trace.StatusCode.ERROR:
                    fail(active, classify(error))
                raise
    finally:
        TASK.reset(task_marker)


def measured(name):
    def decorator(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with span(name):
                return function(*args, **kwargs)
        return wrapped
    return decorator


def carrier():
    database = path()
    if database is None:
        return None
    _, _, prop = sdk(database)
    headers = {}
    prop.inject(headers)
    return headers.get("traceparent")


def remember(db, run_id):
    if context := carrier():
        db.execute("INSERT OR IGNORE INTO run_trace_context VALUES(?,?)", (run_id, context))
        return stored(db, run_id)
    return None


def stored(db, run_id):
    row = db.execute("SELECT traceparent FROM run_trace_context WHERE run_id=?", (run_id,)).fetchone()
    return row[0] if row else None


def task_span(flow, run_id, name):
    if path() is None:
        return span(name)
    with flow.connection() as db:
        parent = stored(db, run_id)
    return span(name, task_id=run_id, traceparent=parent)


def task_action(name):
    def decorator(function):
        @wraps(function)
        def action(self, run_id, *args, **kwargs):
            with task_span(self, run_id, name):
                return function(self, run_id, *args, **kwargs)
        return action
    return decorator


def mark(name, **attrs):
    database = path()
    if database is not None and name in EVENTS:
        trace, _, _ = sdk(database)
        trace.get_current_span().add_event(name, filtered(attrs))


def completed_tool(event, fields):
    database = path()
    duration = fields.get("duration_ms")
    if database is None or event not in {"tool_execution_completed", "tool_execution_failed"} or type(duration) is not int:
        return
    _, tracer, _ = sdk(database)
    ended = time_ns()
    active = tracer.start_span("tool.call", start_time=max(0, ended - duration * 1_000_000),
                               attributes=filtered({"task.id": TASK.get(), "tool.name": fields.get("tool"),
                                                    "tool.duration_ms": duration}))
    if event == "tool_execution_failed":
        fail(active, "tool_parameters" if fields.get("validation") == "schema_or_runtime_error" else "manual_analysis")
    active.end(end_time=ended)


def fail(active, category):
    if active is not None and category in CATEGORIES:
        from opentelemetry.trace import StatusCode
        active.set_attribute("fault.category", category)
        active.set_status(StatusCode.ERROR)


def usage(active, payload):
    if active is None or not isinstance(payload, dict) or not isinstance(payload.get("usage"), dict):
        return
    for remote, field in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
        count = payload["usage"].get(remote)
        if type(count) is int and count >= 0:
            active.set_attribute(f"gen_ai.usage.{field}", count)


def query(task_id=None, *, ids=None, limit=500):
    database = path()
    if database is None or not database.exists():
        return []
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conditions, params = "", []
        if task_id is not None:
            conditions, params = "WHERE task_id=?", [task_id]
        elif ids is not None:
            conditions, params = "WHERE task_id IN (SELECT value FROM json_each(?))", [json.dumps(ids)]
        rows = [dict(row) for row in conn.execute(
            f"SELECT * FROM telemetry_spans {conditions} ORDER BY start_ns DESC LIMIT ?", (*params, limit),
        )]
    for row in rows:
        for field in ("attrs", "events", "links"):
            row[field] = json.loads(row[field])
    return list(reversed(rows))
