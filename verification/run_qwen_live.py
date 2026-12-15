"""Budget-confirmed Qwen validation through the real Deep Agents workflow."""

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from time import perf_counter

from langchain_core.messages import HumanMessage, ToolMessage

from evidence.qwen import MODEL, Qwen, configured_key, create_budget, workspace_base_url
from evidence.sources import retrieve
from evidence.trace import AgentTrace
from evidence.workflow import Workflow, export_csv
from verification.phase2_check import LABELS, ROOT, SCOPE, write_json
from verification.phase2_diagnostic import _snapshot

OUTPUT = ROOT / "verification" / "qwen"
TASK_IDS = tuple(LABELS)
PROBE_TOOL = {"type": "function", "function": {
    "name": "add_one", "description": "Add one to an integer.",
    "parameters": {"type": "object", "properties": {"number": {"type": "integer"}}, "required": ["number"]},
}}


def budget_fen(value):
    try:
        fen = Decimal(value) * 100
        if not fen.is_finite() or not 1 <= fen <= 200 or fen != fen.to_integral_value():
            raise ValueError
        return int(fen)
    except (InvalidOperation, ValueError):
        raise ValueError("请输入 ¥0.01–¥2.00，最多两位小数。") from None


def tool_round_trip(provider):
    prompt = HumanMessage(content="Call add_one with number 41. Then report the tool result as digits.")
    chat = provider.chat(128)
    first = chat.bind_tools([PROBE_TOOL], tool_choice="auto").invoke([prompt])
    call, = first.tool_calls
    if call["name"] != "add_one" or call["args"] != {"number": 41} or not call["id"]:
        raise RuntimeError("Unexpected probe tool call.")
    value = str(call["args"]["number"] + 1)
    tool = ToolMessage(content=value, name="add_one", tool_call_id=call["id"])
    final = chat.bind_tools([PROBE_TOOL], tool_choice="none").invoke([prompt, first, tool])
    if final.tool_calls or str(final.content).strip() != value:
        raise RuntimeError("Unexpected result after probe tool execution.")


def check_basic(provider):
    reply = provider.chat(32).invoke("Reply with OK.")
    if reply.tool_calls or str(reply.content).strip().rstrip(".").upper() != "OK":
        raise RuntimeError("Unexpected minimal model response.")


def load_records(fetch=retrieve):
    query = " OR ".join(f"{pmid}[PMID]" for pmid in TASK_IDS)
    try:
        records = fetch("live", query, limit=3)
        if {r["id"] for r in records} != set(TASK_IDS):
            raise ValueError("PubMed returned an incomplete set")
        source = "fresh_pubmed"
    except Exception as error:
        # The previous phase saved and hashed the original public PubMed records.
        from verification.phase2_check import SNAPSHOT
        _snapshot()
        records = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["records"]
        if {r["id"] for r in records} != set(TASK_IDS):
            raise ValueError("Saved PubMed set is incomplete") from error
        source = f"saved_pubmed_{type(error).__name__}"
    return records, source


def validate(provider, flow, folder, emit, fetch=retrieve, *, independent=False):
    folder.mkdir(parents=True, exist_ok=True)
    outcomes, evaluated = {}, []
    started = perf_counter()
    stage = "A_basic"
    try:
        check_basic(provider)
        outcomes[stage] = "passed"
        stage = "B_tool_round_trip"
        tool_round_trip(provider)
        outcomes[stage] = "passed"
        stage = "pubmed"
        records, source = load_records(fetch)
        write_json(folder / "SOURCE_SNAPSHOT.json", {"source": source, "scope": SCOPE, "records": records})
        outcomes[stage] = source
        for stage, selected in (
            ("D_single", [r for r in records if r["id"] == "34347008"]), ("E_batch", records),
        ):
            run_id = flow.create("live", " OR ".join(f'{r["id"]}[PMID]' for r in selected), SCOPE, independent=independent)
            outcomes[stage] = {"run_id": run_id, "stage": "draft"}
            try:
                run = flow.execute(run_id, provider=provider, snapshot=selected)
            finally:
                for event in AgentTrace(flow, run_id).events():
                    if event["event"] in {"model_request_started", "model_response_received",
                                          "model_request_failed", "budget_exceeded"}:
                        continue
                    fields = {key: value for key, value in event.items() if key != "event"}
                    emit("workflow_event", workflow_event=event["event"], **fields)
                outcomes[stage]["stage"] = flow.get(run_id)["stage"]
            if run["stage"] != "review":
                raise RuntimeError("Review stage not reached.")
            print(f"{stage}: http://127.0.0.1:8765/runs/{run_id}")
            # Exercise the real review transition in a separate QA database; retain the primary run for the user.
            qa = Workflow(folder / "test-review.sqlite3")
            qa_id = qa.create("live", run["query"], run["scope"])
            draft = qa.get(qa_id)
            retrieved = qa._advance(draft, "retrieved", "Test review replay", records=run["records"])
            qa._advance(retrieved, "review", "Test review replay", rows=run["rows"])
            reviewed = qa.review(qa_id, {row["id"]: row["decision"] for row in run["rows"]})
            (folder / f"{stage}_TEST_REVIEW.csv").write_bytes(export_csv(reviewed))
            outcomes[stage]["test_review"] = "QA replay; no medical expert review"
            trace = AgentTrace(flow, run_id).events()
            outcomes[stage]["tool_attempts"] = sum(e["event"] in ("tool_call_requested","screening_tool_confirmed") for e in trace)
            outcomes[stage]["tool_successes"] = sum(e["event"] in ("tool_execution_completed","screening_tool_confirmed") for e in trace)
            outcomes[stage]["structured_submission_success"] = any(
                e["event"] in ("tool_execution_completed","screening_tool_confirmed") and e.get("tool") == "submit_decisions" for e in trace)
            for row in run["rows"]:
                indices = [row["passages"].index(p) for p in row["evidence"] if p in row["passages"]]
                evaluated.append({"task": stage, "pmid": row["id"], "decision": row["decision"],
                                  "reference_ai_unconfirmed": LABELS[row["id"]],
                                  "matches_reference": row["decision"] == LABELS[row["id"]],
                                  "passage_indices": json.dumps(indices),
                                  "evidence_count": len(row["evidence"]),
                                  "located_evidence_count": len(indices),
                                  "semantic_support": "not_reviewed"})
    except Exception as error:
        outcomes["failed_stage"] = stage
        outcomes["error_type"] = type(error).__name__
    finally:
        outcomes["duration_seconds"] = round(perf_counter() - started, 2)
        outcomes["medical_reviewer_actions"] = 0
        outcomes["test_reviewer_actions"] = sum(
            "test_review" in outcomes.get(name, {}) for name in ("D_single", "E_batch")
        )
        tasks = [outcomes[name] for name in ("D_single", "E_batch") if name in outcomes]
        outcomes["metrics"] = {
            "task_success": [sum(t.get("stage") == "review" for t in tasks), 2],
            "structured_submission_success": [sum(bool(t.get("structured_submission_success")) for t in tasks), len(tasks)],
            "tool_success": [sum(t.get("tool_successes", 0) for t in tasks), sum(t.get("tool_attempts", 0) for t in tasks)],
            "evidence_location": [sum(row["located_evidence_count"] for row in evaluated), sum(row["evidence_count"] for row in evaluated)],
            "reference_agreement": [sum(row["matches_reference"] for row in evaluated), len(evaluated)],
        }
        write_json(folder / "VALIDATION_RESULTS.json", outcomes)
        with (folder / "EVIDENCE_EVALUATION.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            fields = ["task", "pmid", "decision", "reference_ai_unconfirmed", "matches_reference",
                      "passage_indices", "evidence_count", "located_evidence_count", "semantic_support"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(evaluated)
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Show plan without credentials or requests.")
    parser.add_argument("--check", action="store_true", help="Make one basic request.")
    parser.add_argument("--workspace-id", help="Use the official dedicated Beijing endpoint for this workspace.")
    args = parser.parse_args()
    try:
        base_url = workspace_base_url(args.workspace_id)
    except ValueError as error:
        parser.error(str(error))
    print(f"DashScope Beijing | {MODEL} | {base_url}")
    if args.check:
        print("仅发送 1 次请求，请 Qwen 回复 OK。费用上限 ¥0.01。")
    else:
        print("Basic request, tool round trip, PubMed, one study, three-study batch, test review and CSV.")
        print("At most 40 requests, 500,000 input and 30,000 output tokens; estimated full token reserve ¥0.46.")
    if args.plan:
        return 0
    try:
        secret = configured_key(args.workspace_id)
    except ValueError as error:
        print(error)
        return 1
    print("API Key 已配置。")
    fen = 1 if args.check else budget_fen(input("Budget in CNY (0.01–2.00, Enter for 2.00): ").strip() or "2")
    print(f"Selected budget ¥{fen / 100:.2f}. Requests stop at the first exhausted limit.")
    if input("Type YES to approve this paid run: ").strip() != "YES":
        return 1
    folder = OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    failure = {}

    def emit(event, **fields):
        if event == "model_request_failed" or (fields.get("http_status") or 0) >= 400:
            failure.update({key: fields[key] for key in ("http_status", "request_id", "transport_error_kind",
                                                         "safe_error_message", "provider_error_code", "transport_phase")
                            if fields.get(key) is not None})
        with (folder / "LIVE_AGENT_TRACE.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": event, **fields},
                                    default=lambda value: value.__name__ if isinstance(value, type) else None,
                                    ensure_ascii=False) + "\n")
    budget = create_budget(fen, basic_only=args.check)
    from evidence.v3_product import ProductProvider
    provider = ProductProvider(secret, budget, emit, workspace_id=args.workspace_id)
    try:
        if args.check:
            try:
                check_basic(provider)
                result = {"A_basic": "passed"}
                print("连接测试通过，Qwen 已回复 OK。")
            except Exception as error:
                result = {"failed_stage": "A_basic", "error_type": type(error).__name__}
            write_json(folder / "VALIDATION_RESULTS.json", result)
        else:
            result = validate(provider, Workflow(ROOT / "instance" / "runs.sqlite3"), folder, emit, independent=True)
    finally:
        provider.client.close()
        write_json(folder / "MODEL_COST_REPORT.json", budget.report())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if failure:
        advice = {
            400: "查看上方的服务端提示。如果只显示 Bad Request，可测试百炼北京工作空间的专属地址。",
            401: "检查百炼 API Key 是否有效，且属于北京地域。",
            402: "检查百炼余额和计费状态。",
            403: "检查工作空间和 qwen-plus 的调用权限。",
            429: "检查百炼配额和限流，额度恢复后再开启一次新验收。",
        }
        print(json.dumps(failure, ensure_ascii=False))
        if failure.get("transport_error_kind") == "remote_protocol_error":
            print("HTTP 连接出现协议错误，未收到完整响应。若单篇任务已处于 retrieved，可在工作台打开该任务继续初筛。")
        else:
            print(advice.get(failure.get("http_status"), "查看脱敏 Trace，检查接口配置或本机网络和 TLS。"))
    print("Results:", folder)
    return int("failed_stage" in result)


if __name__ == "__main__":
    raise SystemExit(main())
