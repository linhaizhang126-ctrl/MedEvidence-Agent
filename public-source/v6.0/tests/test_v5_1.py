from concurrent.futures import ThreadPoolExecutor
import json
import re
import sqlite3
from threading import Barrier, Lock

import pytest
import httpx

from app import create_app
from evidence.task_queue import LeaseLost, LimitReached, Limits, Queue, QueueError
from evidence.worker import Worker
from evidence.workflow import Workflow, WorkflowError


def make_queue(tmp_path, **options):
    return Queue(Workflow(tmp_path / "runs.sqlite3"), **options)


def complete(worker, run_id):
    for _ in range(10):
        state = worker.queue.status(run_id)["state"]
        if state in {"review", "cancelled", "failed"}:
            return state
        assert worker.once()
    pytest.fail("worker did not finish")


def test_background_http_idempotency_review_and_exports(tmp_path):
    database = tmp_path / "runs.sqlite3"
    app = create_app(database)
    with app.test_client() as client:
        page = client.get("/").get_data(as_text=True)
        token = re.search(r'name="token" value="([^"]+)"', page)[1]
        run_path = client.post("/runs", data={"mode": "demo", "token": token}).location
        rid = run_path.split("/")[-1]
        assert client.post(run_path + "/queue", data={"max_retries": "2"}).status_code == 400
        for _ in range(2):
            assert client.post(run_path + "/queue", data={"token": token}).status_code == 303
        assert client.post(run_path + "/execute", data={"token": token}).status_code == 409
        assert client.post(run_path + "/queue/cancel", data={"token": token}).status_code == 303
        assert client.get(run_path + "/queue").json["task"]["state"] == "queued"
        restarted = make_queue(tmp_path)
        assert complete(Worker(restarted), rid) == "review"
        status = client.get(run_path + "/queue").json["task"]
        assert status["processed"] == status["candidates"] == 3
        assert status["tool_calls"] == 6 and status["fee_cny"] == 0
        assert "等待人工复核" in client.get(run_path).get_data(as_text=True)
        rows = restarted.flow.get(rid)["rows"]
        client.post(run_path + "/review", data={"token": token, "review_version": 0,
                    **{f"decision-{row['id']}": row["decision"] for row in rows}})
        assert client.get(run_path + "/evidence.csv").status_code == 200
        assert client.get(run_path + "/queue").json["task"]["state"] == "complete"
        assert not Worker(restarted).once()
        with pytest.raises(WorkflowError):
            restarted.flow.review(rid, {row["id"]: row["decision"] for row in rows})
        assert sum(event["detail"] == "confirmed->queued" for event in restarted.events(rid)) == 1


def test_queue_competing_submissions_and_claims(tmp_path):
    queue = make_queue(tmp_path)
    rid = queue.flow.create("demo")
    synchronization = Barrier(2)

    def submit():
        synchronization.wait(timeout=3)
        return queue.submit(rid)["trace_id"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(submit) for _ in range(2)]
        assert len({future.result() for future in futures}) == 1
        leases = list(pool.map(lambda _: queue.claim(), range(2)))
    assert sum(lease is not None for lease in leases) == 1


def test_expired_worker_cannot_write_and_new_worker_resumes(tmp_path):
    now = [100.0]
    queue = make_queue(tmp_path, clock=lambda: now[0], lease_seconds=5)
    rid = queue.flow.create("demo")
    queue.submit(rid)
    worker = Worker(queue)
    assert worker.once() and worker.once()
    prior = queue.flow.get(rid)["rows"]
    assert len(prior) == 1
    abandoned = queue.claim()
    now[0] += 6
    recovered = queue.claim()
    assert recovered.owner != abandoned.owner
    with queue.flow.connection() as db, pytest.raises(LeaseLost):
        abandoned.fence(db)
    worker.run_claim(recovered)
    assert complete(worker, rid) == "review"
    rows = queue.flow.get(rid)["rows"]
    assert len({row["id"] for row in rows}) == 3 and rows[0] == prior[0]
    assert any("lease_expired" in (item["detail"] or "") for item in queue.events(rid))


def test_worker_safe_pause_resume_and_cancel(tmp_path):
    queue = make_queue(tmp_path)
    rid = queue.flow.create("demo")
    queue.submit(rid)
    active = queue.claim()
    assert queue.control(rid, "pause")["state"] == "pausing"
    assert queue.claim() is None
    Worker(queue).run_claim(active)
    assert queue.status(rid)["state"] == "paused"
    queue.control(rid, "resume")
    worker = Worker(queue)
    assert worker.once()
    assert worker.once()
    queue.control(rid, "cancel")
    assert not worker.once()
    assert queue.status(rid)["state"] == "cancelled"
    assert len(queue.flow.get(rid)["rows"]) == 1
    with pytest.raises(QueueError):
        queue.control(rid, "resume")


def test_shared_rate_and_reservation_limits(tmp_path):
    now = [1000.0]
    clock_lock = Lock()

    def advance(delta):
        with clock_lock:
            now[0] += delta + 0.00001

    queue = make_queue(tmp_path, clock=lambda: now[0], wait=advance)
    left = queue.flow.create("demo")
    right = queue.flow.create("demo")
    for rid in (left, right):
        queue.submit(rid, Limits(max_tokens=12, max_tools=1, request_seconds=2, pubmed_rpm=120))
    a, b = queue.claim(), queue.claim()
    assert a.request_timeout("pubmed", 30, 0) == 2
    assert b.request_timeout("pubmed", 30, 0) == 2
    assert now[0] >= 1000.5
    assert a.request_timeout("local", 60, 12) == 2
    with pytest.raises(LimitReached, match="token_budget"):
        a.request_timeout("local", 60, 1)
    a.tool()
    with pytest.raises(LimitReached, match="tool_budget"):
        a.tool()


def test_queue_rejects_paid_work_and_unconfirmed_v4(tmp_path):
    queue = make_queue(tmp_path)
    with pytest.raises(QueueError, match="禁用付费"):
        queue.submit(queue.flow.create("live", "query", "scope"))
    with pytest.raises(QueueError, match="确认研究标准"):
        queue.submit(queue.flow.create("demo", v4={"draft": {}}))
    with pytest.raises(ValueError, match="cost_fen"):
        Limits(cost_fen=1)
    assert queue.claim() is None


def test_additive_schema_preserves_old_stage_and_payload(tmp_path):
    database = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE runs(id TEXT PRIMARY KEY, stage TEXT NOT NULL, payload TEXT NOT NULL, created TEXT)")
        db.execute("INSERT INTO runs VALUES(?,?,?,?)", ("old", "complete", '{"records":[],"rows":[]}', "yesterday"))
    flow = Workflow(database)
    assert flow.get("old")["stage"] == "complete"
    with flow.connection() as db:
        assert db.execute("SELECT payload FROM runs").fetchone()[0] == '{"records":[],"rows":[]}'
        assert db.execute("SELECT count(*) FROM execution_jobs").fetchone()[0] == 0


def test_v4_offline_confirmation_and_queue(tmp_path):
    from evidence.v4_screen import DEMO_PLAN, versioned_plan

    queue = make_queue(tmp_path)
    confirmed = versioned_plan(DEMO_PLAN, "test")
    rid = queue.flow.create("demo", v4={"confirmed": confirmed, "page_size": 2, "sort": "best-match"})
    queue.submit(rid)
    assert complete(Worker(queue), rid) == "review"
    assert queue.status(rid)["tool_calls"] == 0
    rows = queue.flow.get(rid)["rows"]
    assert len(rows) == 3
    assert all(row["v4_plan_version"] == confirmed["version"] for row in rows)


def test_execution_enforces_tool_limit_and_global_cap(tmp_path):
    queue = make_queue(tmp_path, global_workers=1)
    rid = queue.flow.create("demo")
    queue.submit(rid, Limits(max_tools=0))
    owner = queue.claim()
    extra = queue.flow.create("demo")
    queue.submit(extra)
    assert queue.claim() is None
    worker = Worker(queue)
    worker.run_claim(owner)
    for _ in range(10):
        if queue.status(rid)["state"] == "failed":
            break
        worker.once()
    assert queue.status(rid)["state"] == "failed"
    assert queue.status(rid)["tool_calls"] == 0
    assert queue.flow.get(rid)["rows"] == []


def test_managed_v4_loopback_transport_timeout_and_token_budget(tmp_path, monkeypatch):
    from evidence import v4_screen, v4_product
    from evidence.v4_screen import DEMO_PLAN, versioned_plan

    monkeypatch.setenv("EVIDENCE_V4_LOCAL_PORT", "8791")
    monkeypatch.setenv("EVIDENCE_V4_LOCAL_MODEL", "fixture")
    original_client = httpx.Client
    transmissions = []

    def handle(request):
        body = json.loads(request.content)
        assert str(request.url) == "http://127.0.0.1:8791/v1/chat/completions"
        assert request.extensions["timeout"]["read"] == 2
        transmissions.append(body)
        properties = body["response_format"]["json_schema"]["schema"]["properties"]
        return httpx.Response(200, json={"model": "fixture", "choices": [{
            "finish_reason": "stop", "message": {"content": json.dumps(
                {key: {"answer": "unknown", "sentence": None} for key in properties})},
        }]})

    monkeypatch.setattr(v4_screen.httpx, "Client", lambda **kwargs:
                        original_client(transport=httpx.MockTransport(handle), **kwargs))
    record = {"id": "1", "title": "Trial", "url": "", "types": [],
              "passages": [{"label": "Abstract", "text": "Test record."}]}
    monkeypatch.setattr(v4_product, "search", lambda *args, **kwargs:
                        {"records": [{"position": 1, "article": record}], "total_count": 1})
    queue = make_queue(tmp_path)
    config = {"confirmed": versioned_plan(DEMO_PLAN, "test"), "page_size": 1, "sort": "best-match"}
    rid = queue.flow.create("live", "query", "scope", v4=config)
    worker = Worker(queue)
    queue.submit(rid, Limits(request_seconds=2))
    assert complete(worker, rid) == "review"
    assert len(transmissions) == 1 and queue.status(rid)["token_reserved"] > 600
    restricted = queue.flow.create("live", "query", "scope", v4=config)
    queue.submit(restricted, Limits(max_tokens=0))
    assert complete(worker, restricted) == "failed"
    assert len(transmissions) == 1
