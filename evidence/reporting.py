import json
from collections import Counter
from html import escape
from .screening import DECISIONS


def report_bytes(run, fmt):
    if fmt == "json":
        return json.dumps(run,ensure_ascii=False,indent=2).encode()
    counts = Counter(row["reviewed_decision"] for row in run["rows"])
    lines = ["# 摘要初筛报告",run.get("question") or "未填写科研问题","## 检索策略",run["query"],
             "## 纳排标准",run["scope"],f"来源模式 {run['mode']}，状态 {run['stage']}，共 {len(run['rows'])} 篇",
             "，".join(f"{label} {counts[key]}" for key,label in DECISIONS.items())]
    for row in run["rows"]:
        lines.extend(["## "+row["id"]+" "+row["title"],row["url"],"初筛："+DECISIONS[row["decision"]]+"。"+row["reason"],
                      "复核："+DECISIONS[row["reviewed_decision"]]+"。"+row.get("reviewed_reason",""),row.get("review_note","")])
        lines.extend("> "+item["text"] for item in row["evidence"])
    lines.extend(["## 未完成事项与局限","仅依据摘要。引用的语义支持程度及全文偏倚风险仍需独立评估。"])
    return "\n\n".join(escape(x,quote=False) for x in lines).encode()
