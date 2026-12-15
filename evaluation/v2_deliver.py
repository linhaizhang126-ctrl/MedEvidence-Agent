"""Regenerate V2 delivery tables and local exports without any API calls."""
from collections import Counter
import json
from pathlib import Path

from .v2_report import ROOT, summarize
from .v2_transport import DB, connect
from evidence.trace import AgentTrace
from evidence.workflow import Workflow

PROJECT = ROOT.parent


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def write_report(name, body):
    (PROJECT / name).write_text(body.strip() + "\n", encoding="utf8")


def append_report(name, body):
    path = PROJECT / name
    marker = "\n\n## V2 实测补充\n"
    prior = path.read_text(encoding="utf-8-sig") if path.exists() else "# " + name.removesuffix(".md")
    path.write_text(prior.split(marker)[0].rstrip() + marker + "\n" + body.strip() + "\n", encoding="utf8")


def pct(value):
    return f"{value:.1%}" if value is not None else "待评测"


def main():
    result, errors = summarize()
    write_json(ROOT / "v2-results.json", result)
    write_json(ROOT / "v2-errors.json", errors)
    batch = json.loads(DB.with_name("batch.json").read_text(encoding="utf8"))
    write_json(ROOT / "v2-batch-results.json", batch["milestones"])
    batch_flow = Workflow(PROJECT / "instance/runs.sqlite3")
    trace = AgentTrace(batch_flow, batch["run_id"]).events()
    tool_outcomes = Counter(event["event"] for event in trace)
    write_json(ROOT / "v2-batch-trace.json", trace)
    faults = json.loads((ROOT / "v2-faults.json").read_text(encoding="utf8"))
    ablations = json.loads((ROOT / "v2-ablations.json").read_text(encoding="utf8"))
    with connect() as db:
        trials = [dict(r) for r in db.execute("SELECT * FROM trials ORDER BY run")]
        requests = [dict(r) for r in db.execute("SELECT * FROM requests ORDER BY id")]
    write_json(DB.with_name("raw-experiment.json"), {"trials": trials, "requests": requests})
    write_json(ROOT / "v2-predictions.json", [
        {k: v for k, v in row.items() if k != "result"} for row in trials
    ])
    formal = [g for g in result["groups"] if g["phase"] == "test"]
    test_failures = [t for t in trials if t["phase"] == "test" and t["error"]]
    failures = Counter((t["mode"], t["error"]) for t in test_failures)
    c_rejected = {t["run"] for t in test_failures if t["mode"] == "C" and t["error"] == "RuntimeError"}
    malformed = set()
    malformed_reasons = Counter()
    for request in requests:
        if request["run"] not in c_rejected:
            continue
        for choice in json.loads(request["response"] or "[]"):
            for call in choice.get("message", {}).get("tool_calls", []):
                tool = call["function"]
                if tool["name"] != "submit_decisions":
                    continue
                try:
                    json.loads(tool["arguments"])
                except json.JSONDecodeError:
                    malformed.add(request["run"])
                    malformed_reasons[choice.get("finish_reason")] += 1

    table = "| 模式 | 尝试 | Accuracy | Precision | Recall | F1 | 确定覆盖率 | 误排 | 引用定位 | P95 秒 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    for g in formal:
        percentages = " | ".join(pct(g[k]) for k in ("accuracy", "precision", "recall", "f1", "coverage"))
        table += f"| {g['mode']} | {g['n']} | {percentages} | {g['explicit_false_exclusions']} | {g['located']}/{g['references']} | {g['p95_seconds']:.2f} |\n"
    stability = "、".join(f"{k} {pct(v['all_three_agree'])}" for k, v in result["stability"].items())
    recovery = [f["recovery_success"] for f in faults if f["recovery_success"] is not None]
    batch_lines = "\n".join(f"- {m['target']} 篇阶段完成 {m['completed']}，摘要引用定位 {m['located']}/{m['citations']}，在独立测试库走复核导出得到 {m['qa_csv_rows']} 行。"
                            for m in batch["milestones"])
    batch_calls = [q for q in requests if q["run"] == "batch/" + batch["run_id"]]
    batch_cost = sum(q["estimate"] or 0 for q in batch_calls) / 1e9
    cost = f"""共享账本记录 {result['requests']} 次请求尝试。已返回 Usage 的输入 {result['input']:,}、输出 {result['output']:,} Token，用量折算 **¥{result['known_estimate']:.7f}**。{result['unknown_requests']} 次请求的费用尚未知，仍占预留 **¥{result['unknown_reserve']:.7f}**。已用估算与未知预留合计 ¥{result['known_estimate']+result['unknown_reserve']:.7f}，上限 ¥30。服务商账单尚未核对。"""
    diagnosis = f"""完整 Agent 的正式测试有 {len(c_rejected)} 次未接受提交并返回 RuntimeError。回放保存的响应发现其中 {len(malformed)} 次工具参数无法解析成 JSON，服务商结束原因分布为 {dict(malformed_reasons)}。失败均纳入总体分母。正式阶段错误计数为 {dict(failures)}。"""
    write_report("V2_FINAL_DELIVERY_REPORT.md", f"""# MedEvidence-Agent V2 交付

## 独立筛选评测

开发 100 篇，独立测试 300 篇。正式测试共 {sum(g['n'] for g in formal)} 次尝试，其中 {sum(g['n']-sum(x['failed'] for x in g['confusion'].values()) for g in formal)} 次产出通过校验的筛选结果，含转人工的待定结果。开发、预实验、正式、重复和实测消融合计 {result['attempts']} 次尝试，{result['completed_outputs']} 次通过校验。20/50/100 篇产品批量任务单列。

{table}
A 为直接模型，B 为基础双工具 Agent，C 为完整 Deep Agents 及 Harness。总体 Recall 的纳入样本分母含失败、待定和明确排除。重复的 50 篇三次结果一致率为 {stability}，失败计作不一致。

{diagnosis}

## 真实批量与恢复

{batch_lines}

百篇任务 ID 为 `{batch["run_id"]}`。完成率以通过校验后保存的文献行计算。工具追踪记录 {tool_outcomes["tool_execution_completed"]} 次完成、{tool_outcomes["tool_execution_failed"]} 次失败，详见 [批量 Trace](evaluation/v2-batch-trace.json)。真实工作台保留逐篇复核。测试导出使用独立 SQLite 副本，逐篇医学判断仍待人工。{len(faults)} 次离线故障演练中，专门的中断恢复用例成功 {sum(recovery)}/{len(recovery)}。消融结果见 [ABLATION_REPORT.md](ABLATION_REPORT.md)。

## 费用

{cost}

## 仍需核实

证据语义支持率待人工逐条核实。CLEF 摘要阶段标签来自综述筛选记录，含推断排除项。C 的不合规工具输出仍有明显改善空间。中文自然语言检索转写尚缺独立验证，第三方 LangSmith 的 Python 弃用警告仍待上游修复。

## 可复核交付

[evaluation/v2-predictions.json](evaluation/v2-predictions.json) 保存逐篇试验和失败状态。[evaluation/v2-results.json](evaluation/v2-results.json) 保存混淆矩阵、自然抽样子集、耗时和区间。[DATASET_CARD.md](DATASET_CARD.md) 记录来源和划分。完整响应与用量留在本机 evaluation/private/v2/raw-experiment.json 和 ledger.sqlite3。

回归结果见 [v2-regression.txt](evaluation/v2-regression.txt)，工作台实拍见 [v2-workbench.png](evaluation/v2-workbench.png)。

核心代码位于 evidence/screening.py、evidence/workflow.py、evaluation/v2_run.py、evaluation/v2_transport.py 和 evaluation/v2_report.py。已验证的简历表述见 [RESUME_PROJECT.md](RESUME_PROJECT.md)。
""")
    append_report("EVALUATION_REPORT.md", table + "\n" + diagnosis + "\n\n逐组混淆矩阵、总体和确定结果指标、自然抽样子集及综述聚类 Recall 区间见 [v2-results.json](evaluation/v2-results.json)。20 篇盲审保留作独立人工任务。")
    dev = "| 轮次 | 模式 | Recall | F1 | 覆盖率 | 已知用量估算 ¥ |\n|---|---|---:|---:|---:|---:|\n"
    for g in result["groups"]:
        if g["phase"] not in {"dev1", "dev2"}:
            continue
        dev += f"| {g['phase']} | {g['mode']} | {pct(g['recall'])} | {pct(g['f1'])} | {pct(g['coverage'])} | {g['known_estimate']:.5f} |\n"
    write_report("OPTIMIZATION_REPORT.md", "# 开发集优化\n\n20 篇三组预实验暴露理由过长和传输失败。第一轮在百篇开发集加入分项判断及字数限制。第二轮使用 15 词短理由、单个理由示例和更明确的待定原则。两轮使用相同文献。\n\n" + dev + "\n第二轮是成组变更，随后以开发集优先比较平均召回率，再看 F1 与费用。正式运行前固定方案。\n\n" + diagnosis)
    offline = "\n".join(f"- {a['module']} {'开启' if a['enabled'] else '关闭'} · {a['measure']} · {a['sum']}/{a['n']}" for a in ablations if "enabled" in a)
    pair = ablations[-1]
    write_report("ABLATION_REPORT.md", f"# Harness 消融\n\n离线固定样本策略回放\n\n{offline}\n\n真实 C 组仅移除短理由示例的 {pair['n']} 对开发样本中，可比较且判断一致 {pair['agreement']} 对。样本少且存在失败，原始配对保留在 [v2-ablations.json](evaluation/v2-ablations.json)。\n\n受控故障 {len(faults)} 次，十种故障、两组、每种每组五次。独立中断恢复成功 {sum(recovery)}/{len(recovery)}。离线模型费用 ¥0。重复调用本地记录、用时及拒绝结果见 [v2-faults.json](evaluation/v2-faults.json)。")
    write_report("COST_REPORT.md", f"# V2 成本\n\n{cost}\n\n北京区固定快照 {result['model']}，关闭思考，温度 0，单请求输出上限 512 Token。输入、输出分别按 ¥0.8/百万和 ¥2/百万估算。共享 SQLite 在发前锁定预算，缺 Usage 的预留继续占上限。\n\n批量任务的共记录 {len(batch_calls)} 次请求，已知用量折算 ¥{batch_cost:.7f}，每篇摊销 ¥{batch_cost / max((m["completed"] for m in batch["milestones"]), default=1):.7f}。明细可以按账本中 batch/ 运行 ID 核查。[阿里云百炼模型定价](https://help.aliyun.com/zh/model-studio/qwen-plus)")
    append_report("RESUME_PROJECT.md", "基于 Deep Agents 与 Qwen 构建医学文献初筛工作台，实现真实 PubMed 检索、结构化证据引用校验、逐篇检查点恢复及人工复核导出。构建 300 篇独立测试集，完成三组 900 次正式筛选和 100 次离线故障演练，发现工具参数 JSON 解析失败是完整 Agent 覆盖率下降的主要原因。")
    append_report("INTERVIEW_GUIDE.md", "汇报时先说明 B 在这批摘要上获得更高 Recall，再展示 C 的失败回放。讲清楚证据位置校验的业务价值，并说明证据的语义支持率还需要真实人工核实。金额来自返回用量与官方单价，账单未核对。")
    append_report("ARCHITECTURE_GUIDE.md", "固定样本由 v2_data 生成。v2_run 负责三组实验和防重复申领，v2_transport 在请求发送前使用共享 SQLite 预算，v2_report 从真实记录计算指标，v2_deliver 从账本生成交付文档。模型及工具执行属于 Deep Agents，筛选权限、证据校验、逐篇检查点和预算属于项目代码。")
    append_report("DEMO_GUIDE.md", "双击 run-app.cmd 后在浏览器打开 /evaluation/v2。页面支持查看真实指标、错误、消融和数据下载。用项目虚拟环境执行 python -m evaluation.v2_deliver 按本机账本重建文档和本地原始导出。v2_stages 与 v2_batch --execute 会调用真实模型并占用累计预算。")


if __name__ == "__main__":
    main()
