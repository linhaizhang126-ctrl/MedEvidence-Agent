"""Persistent queue for the local V5.1 worker and operator console."""

import json
from dataclasses import asdict, dataclass
from time import sleep, time
from uuid import uuid4
from . import telemetry as otel

GLOBAL_WORKERS = 4
LEASE_SECONDS = 30
ACTIVE_STATES = ("running", "pausing", "cancelling")
CONTROL = {
    "pause": {"queued": "paused", "recoverable": "paused", "running": "pausing"},
    "resume": {"paused": "queued", "recoverable": "queued"},
    "cancel": {"queued": "cancelled", "recoverable": "cancelled", "paused": "cancelled",
               "running": "cancelling", "pausing": "cancelling", "review": "cancelled"},
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS execution_jobs (
    run_id TEXT PRIMARY KEY REFERENCES runs(id),
    trace_id TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL,
    limits TEXT NOT NULL,
    model TEXT NOT NULL,
    created REAL NOT NULL,
    started REAL,
    ended REAL,
    ready REAL NOT NULL,
    owner TEXT,
    lease_until REAL,
    retries INTEGER NOT NULL DEFAULT 0,
    tool_calls INTEGER NOT NULL DEFAULT 0,
    token_reserved INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS execution_ready ON execution_jobs(state, ready, created);
CREATE TABLE IF NOT EXISTS execution_events (
    sequence INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES execution_jobs(run_id),
    timestamp REAL NOT NULL,
    actor TEXT NOT NULL,
    event TEXT NOT NULL,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS execution_history ON execution_events(run_id, sequence);
CREATE TABLE IF NOT EXISTS execution_rate (
    provider TEXT PRIMARY KEY,
    next_at REAL NOT NULL
);
"""


class QueueError(RuntimeError):
    pass


class LeaseLost(QueueError):
    pass


class LimitReached(QueueError):
    pass


class ControlRequested(QueueError):
    pass


@dataclass(frozen=True)
class Limits:
    max_tools: int = 250
    request_seconds: int = 30
    task_seconds: int = 900
    max_retries: int = 2
    pubmed_rpm: int = 170
    local_rpm: int = 120
    max_tokens: int = 2_000_000
    cost_fen: int = 0

    def __post_init__(self):
        bounds = {
            "max_tools": (0, 1000), "request_seconds": (1, 120), "task_seconds": (1, 3600),
            "max_retries": (0, 4), "pubmed_rpm": (1, 170), "local_rpm": (1, 600),
            "max_tokens": (0, 5_000_000), "cost_fen": (0, 0),
        }
        for key, (low, high) in bounds.items():
            value = getattr(self, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{key} must be an integer in {low}–{high}")


def event(db, run_id, now, actor, action, detail=None):
    # Call sites provide fixed state names, safe IDs, or exception class names.
    db.execute("INSERT INTO execution_events(run_id,timestamp,actor,event,detail) VALUES(?,?,?,?,?)",
               (run_id, now, actor, action, detail))
    otel.mark("queue.transition" if action == "transition" else action)


def current_job(db, run_id):
    return db.execute("SELECT * FROM execution_jobs WHERE run_id=?", (run_id,)).fetchone()


def change(db, job, state, now, actor, reason=None, *, retries=None, ready=None):
    ended = (job["ended"] or now) if state in {"cancelled", "complete", "failed", "review"} else None
    active = state in ACTIVE_STATES
    db.execute(
        """UPDATE execution_jobs SET state=?, ended=?, ready=?, retries=?,
           owner=CASE WHEN ? THEN owner END, lease_until=CASE WHEN ? THEN lease_until END
           WHERE run_id=?""",
        (state, ended, now if ready is None else ready,
         job["retries"] if retries is None else retries, active, active, job["run_id"]),
    )
    event(db, job["run_id"], now, actor, "transition", f"{job['state']}->{state}" + (f":{reason}" if reason else ""))


class Queue:
    def __init__(self, flow, *, clock=time, wait=sleep, lease_seconds=LEASE_SECONDS, global_workers=GLOBAL_WORKERS):
        self.flow = flow
        self.clock, self.wait = clock, wait
        self.lease_seconds = lease_seconds
        if not 1 <= global_workers <= GLOBAL_WORKERS:
            raise ValueError(f"Global worker cap must be in 1–{GLOBAL_WORKERS}")
        self.global_workers = global_workers

    def status(self, run_id):
        with self.flow.connection() as db:
            row = db.execute(
                """SELECT j.*, r.stage, json_array_length(r.payload,'$.records') AS candidates,
                   json_array_length(r.payload,'$.rows') AS processed,
                   (SELECT count(*) FROM json_each(r.payload,'$.paper_errors') AS e
                    WHERE NOT EXISTS (SELECT 1 FROM json_each(r.payload,'$.rows') AS reviewed
                                      WHERE json_extract(reviewed.value,'$.id')=e.key))
                   + (SELECT count(*) FROM json_each(r.payload,'$.rows') AS row
                      WHERE json_extract(row.value,'$.ai_status')='failed') AS failures,
                   json_extract(r.payload,'$.rows[0].v4_model') AS model_identifier
                   FROM execution_jobs j JOIN runs r ON r.id=j.run_id WHERE j.run_id=?""", (run_id,)
            ).fetchone()
        if not row:
            return None
        job = dict(row)
        job["limits"] = json.loads(job["limits"])
        job["elapsed"] = max(0, (job["ended"] or self.clock()) - job["started"]) if job["started"] is not None else 0
        job["fee_cny"] = 0
        job.pop("owner")
        return job

    def events(self, run_id):
        with self.flow.connection() as db:
            return [dict(row) for row in db.execute(
                """SELECT sequence,timestamp,actor,event,detail FROM execution_events
                   WHERE run_id=? ORDER BY sequence""", (run_id,)
            )]

    def submit(self, run_id, limits=Limits()):
        # Acquire the same identity lock as synchronous execution before attaching.
        existing = self.status(run_id)
        if existing:
            return existing
        with self.flow.run_lock(run_id, timeout=1):
            existing = self.status(run_id)
            if existing:
                return existing
            run = self.flow.get(run_id)
            if run["stage"] not in {"draft", "retrieved"}:
                raise QueueError("当前阶段不能加入后台队列。")
            v4 = run.get("v4")
            if v4 and not v4.get("confirmed"):
                raise QueueError("请先确认研究标准。")
            if run["mode"] == "live" and not v4:
                raise QueueError("本阶段后台队列禁用付费模型。")
            model = ("local_v4" if run["mode"] == "live" else
                     "offline_v4" if v4 else "offline_v3")
            now = self.clock()
            with otel.task_span(self.flow, run_id, "queue.submit"), self.flow.connection() as db:
                otel.remember(db, run_id)
                db.execute(
                    """INSERT OR IGNORE INTO execution_jobs
                       (run_id,trace_id,state,limits,model,created,ready) VALUES(?,?,'queued',?,?,?,?)""",
                    (run_id, uuid4().hex, json.dumps(asdict(limits)), model, now, now),
                )
                event(db, run_id, now, "operator", "transition", "confirmed->queued")
        return self.status(run_id)

    def control(self, run_id, action):
        with self.flow.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            job = current_job(db, run_id)
            target = CONTROL.get(action, {}).get(job["state"]) if job else None
            if target is None:
                raise QueueError("当前状态不允许该操作。")
            now = self.clock()
            change(db, job, target, now, "operator", action)
        return self.status(run_id)

    def recover_expired(self, db, now):
        expired = db.execute(
            """SELECT j.*, r.stage FROM execution_jobs j JOIN runs r ON j.run_id=r.id
               WHERE j.state IN ('running','pausing','cancelling') AND j.lease_until<=?""", (now,)
        ).fetchall()
        for job in expired:
            consumed = 0
            if job["state"] in {"pausing", "cancelling"}:
                target = "paused" if job["state"] == "pausing" else "cancelled"
            elif job["stage"] == "review":
                target = "review"
            else:
                target = "recoverable" if job["retries"] < json.loads(job["limits"])["max_retries"] else "failed"
                consumed = int(target == "recoverable")
            with otel.span("worker.recover", task_id=job["run_id"], traceparent=otel.stored(db, job["run_id"])) as traced:
                otel.fail(traced, "worker_interrupted")
                otel.mark("queue.recovered")
                change(db, job, target, now, "scheduler", "lease_expired", retries=job["retries"] + consumed)

    def claim(self):
        with self.flow.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            now = self.clock()
            self.recover_expired(db, now)
            active = db.execute(
                "SELECT count(*) FROM execution_jobs WHERE state IN ('running','pausing','cancelling')"
            ).fetchone()[0]
            if active >= self.global_workers:
                return None
            job = db.execute(
                """SELECT * FROM execution_jobs WHERE state IN ('queued','recoverable') AND ready<=?
                   ORDER BY ready,created,run_id LIMIT 1""", (now,)
            ).fetchone()
            if not job:
                return None
            limits = Limits(**json.loads(job["limits"]))
            if job["started"] is not None and job["started"] + limits.task_seconds <= now:
                change(db, job, "failed", now, "scheduler", "deadline")
                return None
            owner = uuid4().hex
            change(db, job, "running", now, "worker", "claim")
            db.execute("""UPDATE execution_jobs SET owner=?, lease_until=?, started=COALESCE(started,?)
                         WHERE run_id=?""", (owner, now + self.lease_seconds, now, job["run_id"]))
            return Lease(self, job["run_id"], owner, limits, now if job["started"] is None else job["started"])


@dataclass(frozen=True)
class Lease:
    queue: Queue
    run_id: str
    owner: str
    limits: Limits
    started: float

    def fence(self, db):
        job = current_job(db, self.run_id)
        if (not job or job["owner"] != self.owner or job["state"] not in ACTIVE_STATES
            or job["lease_until"] <= self.queue.clock()):
            raise LeaseLost("stale worker lease")
        return job

    def active(self, db):
        job = self.fence(db)
        if job["state"] != "running":
            raise ControlRequested("operator control pending")
        if self.remaining() <= 0:
            raise LimitReached("task_deadline")
        return job

    def remaining(self):
        return self.started + self.limits.task_seconds - self.queue.clock()

    def check(self):
        with self.queue.flow.connection() as db:
            self.active(db)

    def renew(self):
        with self.queue.flow.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            self.fence(db)
            db.execute("UPDATE execution_jobs SET lease_until=? WHERE run_id=?",
                       (self.queue.clock() + self.queue.lease_seconds, self.run_id))

    def tool(self):
        with self.queue.flow.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            job = self.active(db)
            if job["tool_calls"] >= self.limits.max_tools:
                raise LimitReached("tool_budget")
            db.execute("UPDATE execution_jobs SET tool_calls=tool_calls+1 WHERE run_id=?", (self.run_id,))

    def log(self, action, detail=None):
        with self.queue.flow.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            self.fence(db)
            event(db, self.run_id, self.queue.clock(), "worker", action, detail)

    def request_timeout(self, kind, default, tokens):
        rpm = {"pubmed": self.limits.pubmed_rpm, "local": self.limits.local_rpm}[kind]
        while True:
            with self.queue.flow.connection() as db:
                db.execute("BEGIN IMMEDIATE")
                job = self.active(db)
                if job["token_reserved"] + tokens > self.limits.max_tokens:
                    raise LimitReached("token_budget")
                now = self.queue.clock()
                row = db.execute("SELECT next_at FROM execution_rate WHERE provider=?", (kind,)).fetchone()
                delay = row["next_at"] - now if row else 0
                if delay <= 0:
                    db.execute("""INSERT INTO execution_rate VALUES(?,?) ON CONFLICT(provider)
                                  DO UPDATE SET next_at=excluded.next_at""", (kind, now + 60 / rpm))
                    db.execute("UPDATE execution_jobs SET token_reserved=token_reserved+? WHERE run_id=?",
                               (tokens, self.run_id))
                    event(db, self.run_id, now, "worker", "transport_allowed", kind)
                    return min(default, self.limits.request_seconds, max(0.001, self.remaining()))
            self.queue.wait(min(delay, 0.25, max(0.001, self.remaining())))

    def defer_transport(self, kind, delay):
        with self.queue.flow.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            self.fence(db)
            db.execute("""INSERT INTO execution_rate VALUES(?,?) ON CONFLICT(provider)
                          DO UPDATE SET next_at=max(execution_rate.next_at,excluded.next_at)""",
                       (kind, self.queue.clock() + delay))

    def finish(self, error=None):
        with self.queue.flow.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            job = self.fence(db)
            now = self.queue.clock()
            stage = db.execute("SELECT stage FROM runs WHERE id=?", (self.run_id,)).fetchone()[0]
            if job["state"] == "cancelling":
                change(db, job, "cancelled", now, "worker", "safe_boundary")
            elif job["state"] == "pausing":
                change(db, job, "paused", now, "worker", "safe_boundary")
            elif stage == "review":
                change(db, job, "review", now, "worker", "screened")
            elif isinstance(error, LimitReached) or self.remaining() <= 0:
                change(db, job, "failed", now, "worker", str(error) if isinstance(error, LimitReached) else "task_deadline")
            elif error:
                retry_allowed = job["retries"] < self.limits.max_retries
                retries = job["retries"] + int(retry_allowed)
                change(db, job, "recoverable" if retry_allowed else "failed",
                       now, "worker", type(error).__name__, retries=retries, ready=now + min(8, 2 ** retries))
            else:
                change(db, job, "queued", now, "worker", "checkpoint")
