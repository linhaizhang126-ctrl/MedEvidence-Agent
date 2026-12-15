"""Freeze public records, generate a demo trace, or perform one authorized validation."""

import argparse
import csv
import json
import os
import sqlite3
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from evidence.deepseek import BASE_URL, MODEL, Budget
from evidence.sources import retrieve
from evidence.trace import AgentTrace
from evidence.workflow import Workflow, WorkflowError, export_csv

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "verification" / "phase2"
SNAPSHOT = OUTPUT / "SOURCE_SNAPSHOT.json"
SNAPSHOT_HASH = OUTPUT / "SOURCE_SNAPSHOT.sha256"
TASKS = {"A": ["34347008"], "B": ["39526684", "37491419"]}
LABELS = {"34347008": "include", "39526684": "include", "37491419": "exclude"}
LABEL_BASIS = {
    "34347008": "摘要报告随机分配、有氧训练对通常照护，以及成年难治性高血压样本的动态血压。",
    "39526684": "摘要报告老年高血压随机三组，有氧训练与无运动对照，观察动态血压。",
    "37491419": "标题和摘要将研究描述为网络荟萃分析，属于二次研究。",
}
REFERENCE_INDICES = {"34347008": [2, 3, 4], "39526684": [1, 2], "37491419": [1]}
SCOPE = (
    "纳入：成人高血压人群的原始随机对照研究，包含有氧运动组和通常照护或无运动对照，"
    "且摘要报告血压结局。排除：系统综述、荟萃分析、非原始随机研究。"
    "摘要不足以判定时待复核。按摘要判断，不作临床建议。"
)


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_trace(path, events):
    path.write_text("".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events), encoding="utf-8")


def evaluation(snapshot, rows=None, outcomes=None):
    rows = rows or {}
    outcomes = outcomes or {}
    tasks = {pmid: name for name, ids in snapshot["tasks"].items() for pmid in ids}
    fields = ["PMID", "标题", "纳排标准", "临时参考标签", "标注依据", "Agent判断", "判断是否一致",
              "模型所选原文证据", "片段定位", "语义支持度", "人工复核状态", "错误归因"]
    with (OUTPUT / "EVIDENCE_EVALUATION.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in snapshot["records"]:
            key = record["id"]
            row = rows.get(key)
            by_source = row and all(item in record["passages"] for item in row["evidence"])
            task = tasks.get(key)
            failure = ""
            if not row and outcomes.get(task) == "failed":
                failure = "本任务在生成可用初筛前终止，查阅真实 Agent Trace。"
            elif not row and task == "B" and outcomes.get("A") != "review" and outcomes:
                failure = "任务 A 未进入复核，按规则未启动任务 B。"
            writer.writerow({
                "PMID": key, "标题": record["title"], "纳排标准": snapshot["scope"],
                "临时参考标签": snapshot["temporary_labels"][key],
                "标注依据": snapshot["label_basis"][key],
                "Agent判断": row["decision"] if row else "未运行",
                "判断是否一致": (row["decision"] == snapshot["temporary_labels"][key]) if row else "",
                "模型所选原文证据": " | ".join(item["text"] for item in row["evidence"]) if row else "",
                "片段定位": "一致" if by_source else "待检查" if row else "未验证",
                "语义支持度": "待人工确认" if row else "未验证",
                "人工复核状态": "待人工确认" if row else "未运行",
                "错误归因": failure,
            })


def freeze_sources():
    if SNAPSHOT.exists() and json.loads(SNAPSHOT.read_text(encoding="utf-8")).get("snapshot_kind") != "portable_metadata":
        raise SystemExit("快照已存在；保留原快照和事前标签。")
    query = " OR ".join(f"{pmid}[PMID]" for pmid in LABELS)
    records = retrieve("live", query, limit=3)
    if {record["id"] for record in records} != LABELS.keys():
        raise SystemExit("PubMed 记录不完整。")
    payload = {
        "source": "NCBI PubMed E-utilities", "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "query": query, "scope": SCOPE, "tasks": TASKS, "temporary_labels": LABELS, "label_basis": LABEL_BASIS,
        "reference_passage_indices": REFERENCE_INDICES,
        "label_status": "AI 辅助事前参考标签，待用户确认",
        "records": records,
    }
    write_json(SNAPSHOT, payload)
    SNAPSHOT_HASH.write_text(sha256(SNAPSHOT.read_bytes()).hexdigest() + "\n", encoding="ascii")
    evaluation(payload)
    for record in records:
        print(record["id"], record["title"], "| 摘要片段", len(record["passages"]))
    print("公开 PubMed 快照及事前临时标签已保存，未调用模型。")


def offline_trace():
    workflow = Workflow(OUTPUT / "offline-trace.sqlite3")
    run_id = workflow.create("demo")
    screened = workflow.execute(run_id)
    assert screened["stage"] == "review"
    decisions = {row["id"]: row["decision"] for row in screened["rows"]}
    completed = workflow.review(run_id, decisions)
    (OUTPUT / "SIMULATED_EVIDENCE.csv").write_bytes(export_csv(completed))
    events = AgentTrace(workflow, run_id).events()
    write_trace(OUTPUT / "SIMULATED_AGENT_TRACE.jsonl", [dict(event, verification="offline_demo") for event in events])
    print("离线 Demo", [row["decision"] for row in completed["rows"]])
    print("追踪事件数", len(events), "模型工具轮次", sum(e["event"] == "agent_model_turn_completed" for e in events))
    print("模拟工具调用", [e["tool"] for e in events if e["event"] == "tool_call_requested"])
    print("真实 HTTP 模型请求 0 次；真实 Tokens 不适用。")


def live_validation(confirmed):
    if not confirmed:
        raise SystemExit("请先确认预算，再显式传入 --confirm-one-paid-validation。")
    if (os.getenv("EVIDENCE_MODEL", "").strip() != MODEL or
            os.getenv("OPENAI_BASE_URL", "").strip().rstrip("/") != BASE_URL or
            not os.getenv("OPENAI_API_KEY", "").strip()):
        raise SystemExit("缺少经本地隐藏输入的密钥，或模型、官方地址未配置。")
    if (not SNAPSHOT.exists() or not SNAPSHOT_HASH.exists()
            or sha256(SNAPSHOT.read_bytes()).hexdigest() != SNAPSHOT_HASH.read_text().strip()):
        raise SystemExit("缺少固定 PubMed 快照，或 SHA-256 不匹配。")
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    workflow = Workflow(ROOT / "instance" / "runs.sqlite3")
    try:
        with workflow.connection() as db:
            db.execute("INSERT INTO validation_receipts(name) VALUES ('phase2-deepseek-once')")
    except sqlite3.IntegrityError:
        raise SystemExit("本次验证入口已使用；下一轮需要单独授权。") from None
    budget = Budget()
    run_ids, results, outcomes = [], {}, {}
    by_id = {record["id"]: record for record in snapshot["records"]}
    try:
        for name, ids in snapshot["tasks"].items():
            if name == "B" and (outcomes.get("A") != "review" or budget.halted
                                 or budget.max_requests - budget.requests < 2
                                 or budget.max_input - budget.reserved_input < 20_000
                                 or budget.max_output - budget.reserved_output < 2048):
                outcomes["B"] = "skipped"
                break
            query = " OR ".join(f"{pmid}[PMID]" for pmid in ids)
            run_id = workflow.create("live", query, snapshot["scope"])
            run_ids.append(run_id)
            try:
                run = workflow.execute(run_id, budget=budget, snapshot=[by_id[pmid] for pmid in ids])
            except WorkflowError:
                outcomes[name] = "failed"
                break
            outcomes[name] = run["stage"]
            results.update({row["id"]: row for row in run["rows"]})
            print(f"任务 {name} 待人工复核： http://127.0.0.1:8765/runs/{run_id}")
    finally:
        events = [event for run_id in run_ids for event in AgentTrace(workflow, run_id).events()]
        if budget.requests:
            write_trace(OUTPUT / "AGENT_TRACE.jsonl", [dict(event, verification="live_deepseek") for event in events])
        data = budget.report()
        data.update(outcomes=outcomes, run_ids=run_ids, snapshot_sha256=SNAPSHOT_HASH.read_text().strip())
        write_json(OUTPUT / "MODEL_COST_REPORT.json", data)
        evaluation(snapshot, results, outcomes)
        print(json.dumps(data, ensure_ascii=False, indent=2))
    if outcomes.get("A") != "review" or outcomes.get("B") == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "demo", "live"))
    parser.add_argument("--confirm-one-paid-validation", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "live":
        live_validation(args.confirm_one_paid_validation)
    elif args.mode == "freeze":
        freeze_sources()
    else:
        offline_trace()
