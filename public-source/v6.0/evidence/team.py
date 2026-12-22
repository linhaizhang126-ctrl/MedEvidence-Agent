"""Project memberships and append-only review records in a dedicated task database."""

import argparse
from contextlib import closing, contextmanager
import csv
from datetime import datetime, timezone
from getpass import getpass
import json
import io
from pathlib import Path
import re
import secrets
import sqlite3
from time import time
from uuid import uuid4

from werkzeug.security import check_password_hash, generate_password_hash

from .screening import DECISIONS
from .feedback import suggestions
from .task_queue import Queue, change, current_job
from .v4_screen import Plan, versioned_plan
from .workflow import Workflow, csv_cell

AGENT = "worker-service"
UNKNOWN_PASSWORD_HASH = generate_password_hash(secrets.token_urlsafe())
SCHEMA = """
CREATE TABLE IF NOT EXISTS team_users (
    username TEXT PRIMARY KEY, password_hash TEXT, enabled INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS team_projects (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, ai_visible INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS team_members (
    project_id TEXT NOT NULL REFERENCES team_projects(id),
    username TEXT NOT NULL REFERENCES team_users(username),
    role TEXT NOT NULL CHECK(role IN ('owner','reviewer','agent')),
    PRIMARY KEY(project_id, username)
);
CREATE TABLE IF NOT EXISTS team_standards (
    project_id TEXT NOT NULL REFERENCES team_projects(id), version INTEGER NOT NULL,
    draft TEXT NOT NULL, author TEXT NOT NULL, created TEXT NOT NULL,
    PRIMARY KEY(project_id, version)
);
CREATE TABLE IF NOT EXISTS team_approvals (
    project_id TEXT NOT NULL, version INTEGER NOT NULL, approver TEXT NOT NULL, approved TEXT NOT NULL,
    PRIMARY KEY(project_id, version), FOREIGN KEY(project_id,version) REFERENCES team_standards(project_id,version)
);
CREATE TABLE IF NOT EXISTS team_rounds (
    run_id TEXT PRIMARY KEY REFERENCES runs(id), project_id TEXT NOT NULL, version INTEGER NOT NULL,
    reviewer_one TEXT NOT NULL, reviewer_two TEXT NOT NULL CHECK(reviewer_one != reviewer_two),
    agent TEXT NOT NULL, ai_visible INTEGER NOT NULL, finalized TEXT,
    UNIQUE(project_id, version), FOREIGN KEY(project_id,version) REFERENCES team_approvals(project_id,version)
);
CREATE TABLE IF NOT EXISTS team_votes (
    run_id TEXT NOT NULL REFERENCES team_rounds(run_id), paper TEXT NOT NULL, reviewer TEXT NOT NULL,
    decision TEXT NOT NULL, note TEXT NOT NULL, submitted TEXT NOT NULL,
    PRIMARY KEY(run_id, paper, reviewer)
);
CREATE TABLE IF NOT EXISTS team_resolutions (
    run_id TEXT NOT NULL REFERENCES team_rounds(run_id), paper TEXT NOT NULL, owner TEXT NOT NULL,
    decision TEXT NOT NULL, note TEXT NOT NULL, submitted TEXT NOT NULL, PRIMARY KEY(run_id, paper)
);
CREATE TABLE IF NOT EXISTS team_feedback_enabled (
    run_id TEXT PRIMARY KEY REFERENCES team_rounds(run_id)
);
CREATE TABLE IF NOT EXISTS team_feedback_labels (
    run_id TEXT NOT NULL REFERENCES team_feedback_enabled(run_id), paper TEXT NOT NULL,
    decision TEXT NOT NULL CHECK(decision IN ('include','exclude','uncertain')),
    owner TEXT NOT NULL REFERENCES team_users(username), confirmed TEXT NOT NULL,
    PRIMARY KEY(run_id, paper)
);
CREATE TABLE IF NOT EXISTS team_audit (
    seq INTEGER PRIMARY KEY, actor TEXT, project_id TEXT, action TEXT NOT NULL,
    subject TEXT, created TEXT NOT NULL
);
INSERT OR IGNORE INTO team_users(username) VALUES('worker-service');
"""


class TeamError(RuntimeError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def audit(db, actor, action, project=None, subject=None):
    db.execute("INSERT INTO team_audit(actor,project_id,action,subject,created) VALUES(?,?,?,?,?)",
               (actor, project, action, subject, stamp()))


def member(db, project, actor, allowed=("owner", "reviewer")):
    row = db.execute("""SELECT role FROM team_members JOIN team_users USING(username)
                       WHERE project_id=? AND username=? AND enabled=1""", (project, actor)).fetchone()
    if not row:
        raise TeamError(404, "项目不存在。")
    if row["role"] not in allowed:
        raise TeamError(403, "当前角色不能执行此操作。")
    return row["role"]


def assigned(db, project, run_id, actor, allowed=("owner", "reviewer")):
    role = member(db, project, actor, allowed)
    review = db.execute("SELECT * FROM team_rounds WHERE run_id=? AND project_id=?", (run_id, project)).fetchone()
    if not review or (role == "reviewer" and actor not in {review["reviewer_one"], review["reviewer_two"]}):
        raise TeamError(404, "审核任务不存在。")
    return role, review


def get_run(db, run_id):
    return db.execute("SELECT stage,payload FROM runs WHERE id=?", (run_id,)).fetchone()


def paper_votes(db, run_id, paper):
    return db.execute("SELECT * FROM team_votes WHERE run_id=? AND paper=? ORDER BY reviewer",
                      (run_id, paper)).fetchall()


def paper_resolution(db, run_id, paper):
    return db.execute("SELECT * FROM team_resolutions WHERE run_id=? AND paper=?", (run_id, paper)).fetchone()


def screening_rows(db, run_id):
    run = get_run(db, run_id)
    job = current_job(db, run_id)
    if run["stage"] != "review" or not job or job["state"] != "review":
        raise TeamError(409, "文献尚未进入人工复核。")
    return json.loads(run["payload"])


class TeamStore:
    def __init__(self, database):
        path = Path(database)
        if path.exists():
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "team_projects" not in tables and "runs" in tables and db.execute("SELECT 1 FROM runs LIMIT 1").fetchone():
                    raise ValueError("An existing legacy task database cannot be used for collaboration")
        self.flow = Workflow(path)
        self.queue = Queue(self.flow)
        with self.flow.connection() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def transaction(self, *, write=False):
        with self.flow.connection() as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def add_user(self, username, password):
        username = username.lower().strip()
        if (username == AGENT or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,39}", username)
            or not 12 <= len(password) <= 128):
            raise ValueError("用户名需为 3–40 个允许字符，密码需为 12–128 字符。")
        hashed = generate_password_hash(password)
        with self.transaction(write=True) as db:
            db.execute("INSERT INTO team_users(username,password_hash) VALUES(?,?)", (username, hashed))
            audit(db, None, "account_created", subject=username)

    def valid_session(self, actor):
        with self.transaction() as db:
            return bool(db.execute("""SELECT 1 FROM team_users
                                      WHERE username=? AND enabled=1 AND password_hash IS NOT NULL""",
                                   (actor,)).fetchone())

    def login(self, username, password):
        username = username.lower().strip()
        with self.transaction() as db:
            account = db.execute("SELECT password_hash,enabled FROM team_users WHERE username=?",
                                 (username,)).fetchone()
        hashed = account["password_hash"] if account and account["password_hash"] else UNKNOWN_PASSWORD_HASH
        valid = len(password) <= 128 and check_password_hash(hashed, password)
        accepted = bool(valid and account and account["password_hash"] and account["enabled"])
        with self.transaction(write=True) as db:
            audit(db, username if accepted else None, "login_ok" if accepted else "login_denied")
        return username if accepted else None

    def denied(self, actor, endpoint):
        with self.transaction(write=True) as db:
            audit(db, actor, "access_denied", subject=endpoint)

    def projects(self, actor):
        with self.transaction() as db:
            return db.execute("""SELECT id,name,role FROM team_projects
                                 JOIN team_members ON id=project_id
                                 WHERE username=? AND role IN ('owner','reviewer') ORDER BY name,id""",
                              (actor,)).fetchall()

    def create_project(self, actor, name, ai_visible=False):
        name = name.strip()
        if not 1 <= len(name) <= 120:
            raise TeamError(400, "项目名称须为 1–120 字符。")
        pid = uuid4().hex
        with self.transaction(write=True) as db:
            if not db.execute("SELECT 1 FROM team_users WHERE username=? AND password_hash IS NOT NULL AND enabled=1",
                              (actor,)).fetchone():
                raise TeamError(403, "仅人类账号可创建项目。")
            db.execute("INSERT INTO team_projects VALUES(?,?,?)", (pid, name, int(ai_visible)))
            db.executemany("INSERT INTO team_members VALUES(?,?,?)",
                           [(pid, actor, "owner"), (pid, AGENT, "agent")])
            audit(db, actor, "project_created", pid, "ai_visible" if ai_visible else "ai_hidden")
        return pid

    def add_reviewer(self, project, actor, username):
        username = username.lower().strip()
        with self.transaction(write=True) as db:
            member(db, project, actor, ("owner",))
            if not db.execute("SELECT 1 FROM team_users WHERE username=? AND enabled=1 AND password_hash IS NOT NULL",
                              (username,)).fetchone():
                raise TeamError(400, "无可分配的审核账号。")
            updated = db.execute("INSERT OR IGNORE INTO team_members VALUES(?,?,'reviewer')",
                                 (project, username))
            if updated.rowcount:
                audit(db, actor, "reviewer_added", project, username)

    def project_view(self, project, actor):
        with self.transaction() as db:
            role = member(db, project, actor)
            info = db.execute("SELECT * FROM team_projects WHERE id=?", (project,)).fetchone()
            standards = db.execute(
                """SELECT s.*, a.approver, a.approved FROM team_standards s LEFT JOIN team_approvals a
                   USING(project_id,version) WHERE project_id=? AND (?='owner' OR a.approver IS NOT NULL)
                   ORDER BY version DESC""", (project, role),
            ).fetchall()
            rounds = db.execute("""SELECT run_id, version, finalized FROM team_rounds WHERE project_id=?
                                   AND (?='owner' OR ? IN (reviewer_one, reviewer_two)) ORDER BY version DESC""",
                                (project, role, actor)).fetchall()
            reviewers = db.execute("SELECT username FROM team_members WHERE project_id=? AND role='reviewer'",
                                   (project,)).fetchall() if role == "owner" else []
            history = db.execute("SELECT * FROM team_audit WHERE project_id=? ORDER BY seq DESC LIMIT 100",
                                 (project,)).fetchall() if role == "owner" else []
            return role, info, standards, rounds, reviewers, history

    def draft(self, project, actor, content, expected):
        with self.transaction(write=True) as db:
            member(db, project, actor, ("owner",))
            plan = Plan.model_validate_json(content)
            latest = db.execute("SELECT coalesce(max(version),0) FROM team_standards WHERE project_id=?",
                                (project,)).fetchone()[0]
            if latest != expected:
                raise TeamError(409, "标准已有更新，请刷新。")
            db.execute("INSERT INTO team_standards VALUES(?,?,?,?,?)",
                       (project, latest + 1, plan.model_dump_json(), actor, stamp()))
            audit(db, actor, "draft_saved", project, str(latest + 1))

    def approve(self, project, actor, version):
        with self.transaction(write=True) as db:
            member(db, project, actor, ("owner",))
            latest = db.execute("SELECT max(version) FROM team_standards WHERE project_id=?",
                                (project,)).fetchone()[0]
            if latest != version:
                raise TeamError(409, "只能审批当前最新草稿。")
            result = db.execute("INSERT OR IGNORE INTO team_approvals VALUES(?,?,?,?)",
                                (project, version, actor, stamp()))
            if result.rowcount:
                audit(db, actor, "standard_approved", project, str(version))

    def start(self, project, actor, version, first, second, source, limit):
        with self.transaction(write=True) as db:
            member(db, project, actor, ("owner",))
            if first == second or source not in {"demo", "live"}:
                raise TeamError(400, "须分配两位不同的审核人员并选择支持的来源。")
            member(db, project, first, ("reviewer",))
            member(db, project, second, ("reviewer",))
            member(db, project, AGENT, ("agent",))
            standard = db.execute(
                """SELECT s.draft, a.approver FROM team_standards s JOIN team_approvals a USING(project_id,version)
                   WHERE project_id=? AND version=?""", (project, version),
            ).fetchone()
            if not standard:
                raise TeamError(409, "研究标准尚未审批。")
            existing = db.execute("SELECT * FROM team_rounds WHERE project_id=? AND version=?",
                                  (project, version)).fetchone()
            if existing:
                if {first, second} != {existing["reviewer_one"], existing["reviewer_two"]}:
                    raise TeamError(409, "审核任务已分配。")
                run_id = existing["run_id"]
                payload = json.loads(get_run(db, run_id)["payload"])
                if (payload["mode"], payload["limit"]) != (source, limit):
                    raise TeamError(409, "已启动的批次参数不可替换。")
            else:
                plan = Plan.model_validate_json(standard["draft"])
                confirmed = versioned_plan(plan, "human_approved")
                confirmed.update(team_version=version, approver=standard["approver"])
                visible = db.execute("SELECT ai_visible FROM team_projects WHERE id=?", (project,)).fetchone()[0]
                run_id = self.flow.create(source, plan.query, plan.population or plan.query, limit=limit,
                                          independent=True, transaction=db, v4={
                                              "confirmed": confirmed, "draft": confirmed,
                                              "page_size": 10, "sort": "best-match"})
                # Legacy demo creation fixes the query. A team approval always takes precedence.
                db.execute("UPDATE runs SET payload=json_set(payload,'$.query',?) WHERE id=?", (plan.query, run_id))
                db.execute("INSERT INTO team_rounds VALUES(?,?,?,?,?,?,?,NULL)",
                           (run_id, project, version, first, second, AGENT, visible))
                audit(db, actor, "round_assigned", project, run_id)
        self.queue.submit(run_id)
        return run_id

    def view_round(self, project, run_id, actor, *, order=None):
        with self.transaction() as db:
            role, review = assigned(db, project, run_id, actor)
            run = get_run(db, run_id)
            job = current_job(db, run_id)
            payload = json.loads(run["payload"])
            papers = []
            enabled = db.execute("SELECT 1 FROM team_feedback_enabled WHERE run_id=?", (run_id,)).fetchone()
            confirmed = {r["paper"]: r["decision"] for r in db.execute(
                "SELECT paper,decision FROM team_feedback_labels WHERE run_id=?", (run_id,))} if enabled else {}
            if job and job["state"] in {"review", "complete"}:
                for position, row in enumerate(payload["rows"], 1):
                    votes = paper_votes(db, run_id, row["id"])
                    mine = next((vote for vote in votes if vote["reviewer"] == actor), None)
                    shown = [dict(vote) for vote in votes] if len(votes) == 2 else ([dict(mine)] if mine else [])
                    resolution = paper_resolution(db, run_id, row["id"]) if len(votes) == 2 else None
                    papers.append({"id": row["id"], "title": row["title"], "passages": row["passages"],
                                   "original_rank": row.get("original_rank"), "system_rank": row.get("system_rank", position),
                                   "feedback_confirmed": row.get("reviewed_decision") if review["finalized"] else confirmed.get(row["id"]),
                                   "votes": shown, "mine": bool(mine), "conflict": len(votes) == 2
                                   and votes[0]["decision"] != votes[1]["decision"],
                                   "resolution": dict(resolution) if resolution else None,
                                   "ai": {"decision": row["decision"], "reason": row["reason"]}
                                   if review["ai_visible"] else None})
            result = {"role": role, "version": review["version"], "run_id": run_id,
                    "ai_visible": bool(review["ai_visible"]), "papers": papers,
                    "state": job["state"] if job else "awaiting_queue", "finalized": review["finalized"],
                    "processed": len(payload["rows"]), "candidates": len(payload["records"]),
                    "source": payload["mode"], "feedback": None}
        if enabled and papers:
            confirmed = {paper["id"]: paper["feedback_confirmed"] for paper in papers if paper["feedback_confirmed"]}
            result["feedback"] = suggestions(papers, confirmed)
            rank = {rid: i for i, rid in enumerate(result["feedback"]["pending_ids"], 1)}
            for paper in papers:
                paper["feedback_rank"] = rank.get(paper["id"])
            key = "system_rank" if order == "bm25" else "feedback_rank"
            result["order"] = "bm25" if order == "bm25" else "feedback"
            papers.sort(key=lambda paper: (bool(paper["feedback_confirmed"]), paper.get(key) or paper["system_rank"]))
        return result

    def enable_feedback(self, project, run_id, actor):
        with self.transaction(write=True) as db:
            assigned(db, project, run_id, actor, ("owner",))
            screening_rows(db, run_id)
            if db.execute("INSERT OR IGNORE INTO team_feedback_enabled VALUES(?)", (run_id,)).rowcount:
                audit(db, actor, "feedback_enabled", project, run_id)

    def confirm_feedback(self, project, run_id, actor, paper):
        with self.transaction(write=True) as db:
            assigned(db, project, run_id, actor, ("owner",))
            payload = screening_rows(db, run_id)
            enabled = db.execute("SELECT 1 FROM team_feedback_enabled WHERE run_id=?", (run_id,)).fetchone()
            if not enabled or paper not in {r["id"] for r in payload["rows"]}:
                raise TeamError(409, "文献未启用逐篇反馈确认。")
            votes = paper_votes(db, run_id, paper)
            resolved = paper_resolution(db, run_id, paper)
            if len(votes) != 2 or (votes[0]["decision"] != votes[1]["decision"] and not resolved):
                raise TeamError(409, "请完成双审及必要的冲突裁决。")
            decision = (resolved or votes[0])["decision"]
            if db.execute("INSERT OR IGNORE INTO team_feedback_labels VALUES(?,?,?,?,?)",
                          (run_id, paper, decision, actor, stamp())).rowcount:
                audit(db, actor, "feedback_confirmed", project, run_id + "/" + paper)

    def authorize_round(self, project, run_id, actor, allowed=("owner", "reviewer")):
        with self.transaction() as db:
            assigned(db, project, run_id, actor, allowed)

    def monitoring_rounds(self, project, actor):
        with self.transaction() as db:
            member(db, project, actor, ("owner",))
            return [row["run_id"] for row in db.execute("SELECT run_id FROM team_rounds WHERE project_id=?", (project,))]

    def vote(self, project, run_id, actor, paper, decision, note):
        with self.transaction(write=True) as db:
            assigned(db, project, run_id, actor, ("reviewer",))
            payload = screening_rows(db, run_id)
            if decision not in DECISIONS or len(note) > 1000 or paper not in {r["id"] for r in payload["rows"]}:
                raise TeamError(400, "文献或复核提交无效。")
            existing = db.execute("SELECT decision,note FROM team_votes WHERE run_id=? AND paper=? AND reviewer=?",
                                  (run_id, paper, actor)).fetchone()
            if existing:
                if (existing["decision"], existing["note"]) != (decision, note):
                    raise TeamError(409, "审核意见已锁定。")
                return
            db.execute("INSERT INTO team_votes VALUES(?,?,?,?,?,?)",
                       (run_id, paper, actor, decision, note, stamp()))
            audit(db, actor, "vote_recorded", project, run_id + "/" + paper)

    def resolve(self, project, run_id, actor, paper, decision, note):
        with self.transaction(write=True) as db:
            assigned(db, project, run_id, actor, ("owner",))
            screening_rows(db, run_id)
            votes = paper_votes(db, run_id, paper)
            if len(votes) != 2 or votes[0]["decision"] == votes[1]["decision"]:
                raise TeamError(409, "仅可裁决已有双审的分歧。")
            if decision not in DECISIONS or not 1 <= len(note.strip()) <= 1000:
                raise TeamError(400, "须填写有效裁决与理由。")
            result = db.execute("INSERT OR IGNORE INTO team_resolutions VALUES(?,?,?,?,?,?)",
                                (run_id, paper, actor, decision, note, stamp()))
            if not result.rowcount:
                raise TeamError(409, "该裁决已锁定。")
            audit(db, actor, "conflict_resolved", project, run_id + "/" + paper)

    def finalize(self, project, run_id, actor):
        with self.transaction(write=True) as db:
            _, review = assigned(db, project, run_id, actor, ("owner",))
            if review["finalized"]:
                return
            payload = screening_rows(db, run_id)
            now = stamp()
            for row in payload["rows"]:
                votes = paper_votes(db, run_id, row["id"])
                resolution = paper_resolution(db, run_id, row["id"])
                if len(votes) != 2 or (votes[0]["decision"] != votes[1]["decision"] and not resolution):
                    raise TeamError(409, "全部双审及冲突裁决完成后才可批准。")
                final = resolution or votes[0]
                row.update(reviewed_decision=final["decision"], reviewed_at=now,
                           reviewed_reason=final["note"] if resolution else "双人审核意见一致。",
                           review_note="")
            db.execute("UPDATE runs SET stage='complete',payload=? WHERE id=?",
                       (json.dumps(payload, ensure_ascii=False), run_id))
            change(db, current_job(db, run_id), "complete", time(), "operator", "team_approved")
            db.execute("UPDATE team_rounds SET finalized=? WHERE run_id=?", (now, run_id))
            audit(db, actor, "final_review_approved", project, run_id)

    def export(self, project, run_id, actor):
        with self.transaction() as db:
            _, review = assigned(db, project, run_id, actor)
            if not review["finalized"]:
                raise TeamError(409, "须先正式批准审核。")
            run = get_run(db, run_id)
            output = io.StringIO(newline="")
            writer = csv.writer(output)
            columns = ["标准版本", "文献编号", "标题", "最终结论", "判断依据", "复核时间"]
            writer.writerow(columns + (["AI 建议", "AI 理由"] if review["ai_visible"] else []))
            for row in json.loads(run["payload"])["rows"]:
                values = [str(review["version"]), row["id"], row["title"], DECISIONS[row["reviewed_decision"]],
                          row["reviewed_reason"], row["reviewed_at"]]
                if review["ai_visible"]:
                    values.extend([DECISIONS[row["decision"]], row["reason"]])
                writer.writerow(map(csv_cell, values))
            return output.getvalue().encode("utf-8-sig")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Provision a human team account without putting passwords on the command line.")
    parser.add_argument("username")
    parser.add_argument("--db", type=Path, default=Path("instance/collaboration.sqlite3"))
    args = parser.parse_args()
    if args.db.resolve() == Path("instance/runs.sqlite3").resolve():
        parser.error("Use a separate collaboration database")
    password = getpass("Password: ")
    if getpass("Confirm password: ") != password:
        parser.error("Passwords do not match")
    TeamStore(args.db).add_user(args.username, password)
