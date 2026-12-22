"""SQLite checkpoints, screening, and final human review."""

import csv
import io
import json
import os
import re
import sqlite3
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import monotonic, time
from datetime import datetime, timezone
from uuid import uuid4

from .screening import DECISIONS, DemoChatModel, screen
from .sources import DEMO_QUERY, DEMO_SCOPE, PubMedError, retrieve
from .trace import AgentTrace
from .task_queue import SCHEMA, QueueError, change, current_job, event as queue_event
from . import telemetry as otel

NEXT_STAGE = {"draft": "retrieved", "retrieved": "review", "review": "complete"}


class WorkflowError(Exception):
    pass


def live_model_ready():
    return all(os.getenv(name, "").strip() for name in ("EVIDENCE_MODEL", "OPENAI_API_KEY"))


class Workflow:
    def __init__(self, database):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    stage TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS agent_trace (
                    id INTEGER PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    event TEXT NOT NULL,
                    created TEXT NOT NULL,
                    details TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS agent_trace_run ON agent_trace(run_id, id);
                CREATE TABLE IF NOT EXISTS validation_receipts (
                    name TEXT PRIMARY KEY,
                    created TEXT DEFAULT CURRENT_TIMESTAMP
                );
            """)
            db.executescript(SCHEMA)
            db.execute(otel.TASK_TABLE)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.database)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _event(db, run_id, note):
        db.execute("INSERT INTO events(run_id, note) VALUES (?, ?)", (run_id, note))

    def create(self, mode, query="", scope="", *, limit=6, question="", independent=False, v4=None, transaction=None):
        if mode == "demo":
            query, scope = DEMO_QUERY, DEMO_SCOPE
        elif mode != "live" or not query.strip() or not scope.strip() or max(len(query), len(scope)) > 1000:
            raise WorkflowError("请填写检索式和纳入范围，每项最多 1000 字。")
        if type(limit) is not int or not 1 <= limit <= 100 or len(question)>1000:
            raise WorkflowError("上限为1–100篇，问题最长1000字。")
        run_id = uuid4().hex
        payload = {"mode": mode, "query": query.strip(), "scope": scope.strip(), "limit":limit, "question":question, "independent":independent, "records": [], "rows": []}
        if v4 is not None:
            payload["v4"] = v4
        with otel.span("task.create", task_id=run_id), (
            self.connection() if transaction is None else nullcontext(transaction)
        ) as db:
            db.execute("INSERT INTO runs(id, stage, payload) VALUES (?, 'draft', ?)",
                       (run_id, json.dumps(payload, ensure_ascii=False)))
            self._event(db, run_id, "已创建任务，等待确认检索范围。")
            otel.remember(db, run_id)
        return run_id

    def get(self, run_id):
        with self.connection() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(run_id)
            events = db.execute(
                "SELECT note, created FROM events WHERE run_id = ? ORDER BY seq", (run_id,),
            ).fetchall()
        return {**json.loads(row["payload"]), "id": run_id, "stage": row["stage"],
                "events": [dict(event) for event in events], "created": row["created"]}

    def recent(self):
        with self.connection() as db:
            rows = db.execute("SELECT id FROM runs ORDER BY created DESC, rowid DESC LIMIT 8").fetchall()
        return [self.get(row["id"]) for row in rows]

    def _advance(self, run, stage, note, *, managed=None, **updates):
        if NEXT_STAGE.get(run["stage"]) != stage:
            raise WorkflowError("不允许跳过任务阶段。")
        payload = {k:v for k,v in run.items() if k not in {"id","stage","created","events"}}
        payload.update(updates)
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if managed:
                managed.fence(db)
            job = current_job(db, run["id"]) if stage == "complete" else None
            if job and job["state"] != "review":
                raise WorkflowError("后台任务当前不允许提交人工复核。")
            result = db.execute(
                "UPDATE runs SET stage = ?, payload = ? WHERE id = ? AND stage = ? AND COALESCE(json_extract(payload,'$.review_version'),0)=?",
                (stage, json.dumps(payload, ensure_ascii=False), run["id"], run["stage"],run.get("review_version",0)),
            )
            if result.rowcount != 1:
                raise WorkflowError("任务已被更新，请刷新页面。")
            self._event(db, run["id"], note)
            if job:
                change(db, job, "complete", time(), "operator", "review_confirmed")
        return self.get(run["id"])

    def _stop(self, run, note):
        with self.connection() as db:
            db.execute(
                """INSERT INTO events(run_id, note) SELECT id, ? FROM runs
                   WHERE id = ? AND stage = ?""",
                (note, run["id"], run["stage"]),
            )
        raise WorkflowError(note)

    @contextmanager
    def run_lock(self, run_id, *, timeout=0):
        lock = sqlite3.connect(self.database.with_name(self.database.name+"."+run_id+".lock"),timeout=timeout)
        try:
            try:
                lock.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as error:
                raise WorkflowError("任务正在执行。") from error
            yield
        finally:
            lock.close()

    @otel.task_action("task.execute")
    def execute(self, run_id, simulate_interrupt=False, *, managed=None, **options):
        self.get(run_id)
        with self.run_lock(run_id):
            with self.connection() as db:
                if current_job(db, run_id) and managed is None:
                    raise WorkflowError("任务已交给后台队列。")
                if managed:
                    if managed.run_id != run_id:
                        raise WorkflowError("后台领取标识不匹配。")
                    managed.active(db)
                else:
                    db.execute("DELETE FROM validation_receipts WHERE name=?", ("cancel-"+run_id,))
            return self._execute(run_id, simulate_interrupt, managed=managed, **options)

    def _execute(self, run_id, simulate_interrupt=False, *, budget=None, snapshot=None, provider=None,
                 pmid=None, manual=False, max_papers=None, managed=None):
        run = self.get(run_id)
        if run["stage"] not in {"draft", "retrieved"}:
            return run
        if manual:
            if not pmid or pmid not in run.get("paper_errors",{}) or any(r["id"]==pmid for r in run["rows"]):
                raise WorkflowError("仅可将初筛失败的文献转入人工复核。")
            original=next(r for r in run["records"] if r["id"]==pmid)
            rows=[*run["rows"],dict(original,decision="uncertain",reason="自动初筛失败，需人工核对原文。",
                                    ai_status="failed",evidence=[],passage_indices=[],location_verified=False)]
            with self.connection() as db:
                db.execute("UPDATE runs SET payload=json_set(payload,'$.rows',json(?)) WHERE id=? AND stage='retrieved'",
                           (json.dumps(rows,ensure_ascii=False),run_id))
                self._event(db,run_id,"转入人工复核 PMID "+pmid)
            if len(rows)==len(run["records"]):
                return self._advance(self.get(run_id),"review","所有文献已进入复核队列。")
            return self.get(run_id)
        v4 = run.get("v4")
        if v4 and not v4.get("confirmed"):
            self._stop(run, "请先确认结构化筛选标准。")
        if v4 and run["stage"] == "retrieved" and provider is None:
            self._stop(run, "逐项初筛需要 V4 本地模型或离线演示。")
        if not v4 and run["mode"] == "live" and provider is None and not live_model_ready():
            self._stop(run, "实时模式需要配置模型名称和 API 密钥。")
        from .deepseek import MODEL, chat_model, model_client

        configured = os.getenv("EVIDENCE_MODEL", "").strip().lower()
        configured_url = os.getenv("OPENAI_BASE_URL", "").lower()
        deepseek = not v4 and provider is None and run["mode"] == "live" and ("deepseek" in configured or "api.deepseek.com" in configured_url)
        if deepseek and budget is None:
            self._stop(run, "DeepSeek 真实验证请从有预算的独立入口执行。")
        trace = AgentTrace(self, run_id)
        model_label = "demo" if run["mode"] == "demo" else provider.model if provider else MODEL if deepseek else "configured_model"

        def emit(event, **fields):
            if managed and event == "tool_call_requested":
                managed.tool()
            trace.emit(event, **{"stage": run["stage"], "mode": run["mode"], "model": model_label, **fields})

        deadline = monotonic()+600
        def check_dispatch(request=None):
            remaining=deadline-monotonic()
            with self.connection() as db:
                cancelled=db.execute("SELECT 1 FROM validation_receipts WHERE name=?",("cancel-"+run_id,)).fetchone()
            if cancelled or remaining<=0:
                raise WorkflowError("已暂停：用户取消或执行期限已到。")
            if request is not None:
                limits=request.extensions.get("timeout",{})
                request.extensions["timeout"]={key:min(value or 30,remaining) for key,value in limits.items()}
        emit.check_dispatch=check_dispatch
        emit("run_started")
        if run["stage"] == "draft":
            try:
                with otel.span("literature.retrieve"):
                    if v4:
                        from .v4_product import acquire

                        records, search_metadata = acquire(run, snapshot)
                    else:
                        opts = {"limit":run["limit"]} if run.get("limit",6)!=6 else {}
                        records = retrieve(run["mode"], run["query"], **opts) if snapshot is None else snapshot
            except PubMedError as error:
                emit("run_failed", error_type=type(error))
                self._stop(run, str(error))
            except QueueError:
                raise
            except Exception as error:
                emit("run_failed", error_type=type(error))
                self._stop(run, f"检索暂未完成（{type(error).__name__}），可重试。")
            updates = {"records": records}
            if v4:
                updates["v4"] = {**v4, "search": search_metadata}
            with otel.span("checkpoint.save"):
                run = self._advance(run, "retrieved", f"已保存 {len(records)} 条来源记录。", managed=managed, **updates)
            if v4 or managed:
                return run
            if simulate_interrupt and run["mode"] == "demo":
                emit("run_interrupted")
                self._stop(run, "模拟中断。检索结果已保存，可以从初筛继续。")
        try:
            if not run["records"]:
                rows = []
            elif (managed or v4 or run["mode"] == "live") and provider is not None:
                with provider.task_trace(run_id, emit):
                    if managed or run.get("independent"):
                        rows = list(run["rows"])
                        completed = {r["id"] for r in rows}
                        for record in run["records"]:
                            if record["id"] in completed or (pmid and record["id"]!=pmid):
                                continue
                            if max_papers is not None and len(rows)-len(completed)>=max_papers:
                                break
                            if managed:
                                managed.check()
                                managed.log("paper_started", record["id"])
                            with self.connection() as db:
                                stopped = not managed and db.execute("SELECT 1 FROM validation_receipts WHERE name=?",("cancel-"+run_id,)).fetchone()
                                self._event(db,run_id,"待执行 PMID "+record["id"])
                            if stopped or monotonic()>=deadline:
                                raise WorkflowError("已暂停")
                            try:
                                with otel.span("paper.screen"):
                                    if hasattr(provider,"screen_record"):
                                        checked = provider.screen_record(record,run["scope"])
                                    else:
                                        checked = screen([record],run["scope"],provider.chat(),trace=emit)
                                if managed and [row["id"] for row in checked] != [record["id"]]:
                                    raise ValueError("Invalid managed checkpoint identity")
                            except QueueError:
                                raise
                            except Exception as error:
                                with self.connection() as db:
                                    if managed:
                                        db.execute("BEGIN IMMEDIATE")
                                        managed.fence(db)
                                    db.execute("UPDATE runs SET payload=json_set(payload,?,?) WHERE id=? AND stage='retrieved'",
                                               ('$."paper_errors"."'+record["id"]+'"',type(error).__name__,run_id))
                                    self._event(db,run_id,"初筛失败 PMID "+record["id"]+" "+type(error).__name__)
                                # Unsettled provider requests halt the budget; local output failures are isolated.
                                if isinstance(error,WorkflowError):
                                    raise
                                if isinstance(error,(ValueError,RuntimeError)) and not getattr(getattr(provider,"budget",None),"halted",False):
                                    from .deepseek import BudgetExceeded
                                    if not isinstance(error,BudgetExceeded):
                                        continue
                                raise
                            rows.extend(checked)
                            with otel.span("checkpoint.save"), self.connection() as db:
                                if managed:
                                    db.execute("BEGIN IMMEDIATE")
                                    managed.fence(db)
                                db.execute("UPDATE runs SET payload=json_remove(json_set(payload,'$.rows',json(?)),?) WHERE id=? AND stage='retrieved'",(json.dumps(rows,ensure_ascii=False),'$.\"paper_errors\".\"'+record['id']+'\"',run_id))
                                failed = any(row.get("ai_status") == "failed" for row in checked)
                                note = "转入人工复核 PMID " if failed else "已通过片段校验 PMID "
                                self._event(db,run_id,note+record["id"])
                                if managed:
                                    queue_event(db,run_id,managed.queue.clock(),"worker",
                                                "paper_referred" if failed else "paper_completed",record["id"])
                    else:
                        rows = screen(run["records"], run["scope"], provider.chat(), trace=emit)
            elif deepseek:
                with model_client(budget, emit) as client:
                    rows = screen(run["records"], run["scope"], chat_model(client), trace=emit)
            elif run["mode"] == "demo":
                from .traced_demo import TracedDemo
                rows = screen(run["records"], run["scope"], TracedDemo(), trace=emit)
            else:
                from langchain_openai import ChatOpenAI

                model = ChatOpenAI(model=os.environ["EVIDENCE_MODEL"].strip(), timeout=30, max_retries=0)
                rows = screen(run["records"], run["scope"], model, trace=emit)
        except QueueError:
            raise
        except Exception as error:
            emit("run_failed", error_type=type(error))
            self._stop(run, f"初筛暂未完成（{type(error).__name__}），已保留检索结果。")
        if len(rows)!=len(run["records"]):
            return self.get(run_id)
        run = self._advance(self.get(run_id), "review", f"初筛完成，共 {len(rows)} 条，等待人工确认。",
                            managed=managed, rows=rows)
        emit("review_required", row_count=len(rows))
        return run

    @otel.task_action("review.comment")
    def save_review(self, run_id, pmid, decision, reason, note, *, expected_version=None):
        if decision not in DECISIONS or max(len(note),len(reason))>1000:
            raise WorkflowError("复核内容无效。")
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            job = current_job(db, run_id)
            if job and job["state"] != "review":
                raise WorkflowError("后台任务当前不允许保存人工复核。")
            record=db.execute("SELECT payload FROM runs WHERE id=? AND stage='review'",(run_id,)).fetchone()
            if not record:
                raise WorkflowError("任务不在复核阶段。")
            payload=json.loads(record["payload"])
            row=next((r for r in payload["rows"] if r["id"]==pmid),None)
            if row is None:
                raise WorkflowError("任务中没有该文献。")
            if expected_version is not None and expected_version != str(payload.get("review_version",0)):
                raise WorkflowError("其他窗口已保存新版本，请刷新后核对。")
            payload["review_version"]=payload.get("review_version",0)+1
            row.update(reviewed_decision=decision,reviewed_reason=reason or row["reason"],review_note=note,
                       reviewed_at=datetime.now(timezone.utc).isoformat())
            db.execute("UPDATE runs SET payload=? WHERE id=?",(json.dumps(payload,ensure_ascii=False),run_id))
            self._event(db,run_id,"保存单篇复核 "+pmid+" "+decision)

    @otel.task_action("review.approve")
    def review(self, run_id, decisions, notes=None, reasons=None, *, expected_version=None):
        run = self.get(run_id)
        if run["stage"] != "review":
            raise WorkflowError("当前任务处于其他阶段，请刷新页面。")
        if set(decisions) != {row["id"] for row in run["rows"]} or any(
            value not in DECISIONS for value in decisions.values()
        ):
            raise WorkflowError("请确认表中每条记录的最终状态。")
        if expected_version is not None and expected_version != str(run.get("review_version",0)):
            raise WorkflowError("其他窗口已保存新版本，请刷新后核对。")
        notes, reasons = notes or {}, reasons or {}
        if any(len(v)>1000 for v in [*notes.values(),*reasons.values()]):
            raise WorkflowError("复核理由或备注最长1000字。")
        now=datetime.now(timezone.utc).isoformat()
        rows = [{**row, "reviewed_decision": decisions[row["id"]], "reviewed_at":now,
                 "reviewed_reason":reasons.get(row["id"]) or row["reason"],"review_note":notes.get(row["id"],"")} for row in run["rows"]]
        revised = sum(row["decision"] != row["reviewed_decision"] for row in rows)
        run = self._advance(run, "complete", f"人工确认完成，调整 {revised} 条初筛判断。", rows=rows)
        AgentTrace(self, run_id).emit("run_completed", stage="complete", mode=run["mode"], row_count=len(rows))
        return run


def csv_cell(value):
    if re.match(r"^[\s\ufeff]*[=+@－＝＋＠-]", value) or value.startswith(("\t", "\r", "\n")):
        return "'" + value
    return value

def export_csv(run):
    if run["stage"] != "complete":
        raise WorkflowError("确认人工复核后才可导出。")
    result = io.StringIO(newline="")
    writer = csv.writer(result)
    writer.writerow(["来源模式", "编号", "标题", "初筛", "复核", "初筛理由", "来源片段", "来源链接","复核理由","审核备注","审核时间"])
    for row in run["rows"]:
        excerpts = " | ".join(f'{item["label"]} · {item["text"]}' for item in row["evidence"])
        writer.writerow([csv_cell(value) for value in [
            "合成示例" if run["mode"] == "demo" else "PubMed", row["id"], row["title"],
            DECISIONS[row["decision"]], DECISIONS[row["reviewed_decision"]],
            row["reason"], excerpts, row["url"],row.get("reviewed_reason",""),row.get("review_note",""),row.get("reviewed_at",""),
        ]])
    return result.getvalue().encode("utf-8-sig")
