"""Write auditable snapshot reports from completed trials. Run after the paid workers stop."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from .v3_report import report,ROOT,OUT,connect,DB,CACHE
from .v3_metrics import summarize


def read(name):
    return json.loads((OUT/name).read_text(encoding="utf8"))


def write(name,body):
    (ROOT/name).write_text(body.strip()+"\n",encoding="utf8")


def supplement(name,body):
    p=ROOT/name
    marker="\n\n## V3 实测\n"
    old=p.read_text(encoding="utf-8-sig").split(marker)[0].rstrip()
    p.write_text(old+marker+"\n"+body.strip()+"\n",encoding="utf8")


def percent(v):
    return f"{v:.1%}" if v is not None else "待评测"


def table(groups):
    head="| 方案 | 篇数 | Accuracy | Precision | Recall | F1 | 实际保留率 | 转人工 | 执行失败 | 单篇 ¥ | P95 秒 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    for g in groups:
        values=" | ".join(percent(g[key]) for key in ("accuracy","precision","recall","f1","retained","review","failures"))
        head+=f"| {g['mode']} | {g['n']} | {values} | {g['per_document']:.5f} | {g['p95_seconds']:.2f} |\n"
    return head


def main():
    groups,cost=report()
    result=read("results.json")
    rows=read("predictions.json")
    split=read("split.json")
    formal=[g for g in groups if g["phase"]=="test"]
    development=[g for g in groups if g["phase"]=="dev_fixed"]
    complete=len(formal)==4 and all(g["n"]==len(split) for g in formal)
    probes=read("factors.json")
    ablate=read("ablations.json")
    brief=[]
    for name in sorted({p["variant"] for p in probes}):
        v=[p for p in probes if p["variant"]==name]
        brief.append(dict(variant=name,n=len(v),first_parsed=sum(p["parsed"] for p in v),first_valid=sum(p["validated"] for p in v),
            valid_after_repair=sum(p["recovered"] for p in v)))
    (OUT/"factor-summary.json").write_text(json.dumps(brief,indent=2),encoding="utf8")
    root_text="\n".join(f"- {p['variant']} · {p['n']} 篇 · 首次合法 {p['first_valid']} · 有限修复后合法 {p['valid_after_repair']}" for p in brief)
    minimal=next((g for g in groups if g["phase"]=="context"),{})
    chosen=[r for r in rows if r["phase"]=="test"] if rows and "phase" in rows[0] else [r for r in rows if r["run"].startswith("v3/test/")]
    panel=[]
    for category in ("include","exclude","uncertain","disagreement"):
        for r in chosen:
            if len([s for s in panel if s["category"]==category])>=2:break
            if r["prediction"]=="failed" or not r["indices"] or any(s["id"]==r["id"] for s in panel):continue
            if (r["prediction"]!=category if category!="disagreement" else r["prediction"]==r["label"]):continue
            panel.append({**{k:r[k] for k in ("id","run","pmid")},"category":category})
    if len(panel)==8 and not (OUT/"blind-panel.json").exists():
        (OUT/"blind-panel.json").write_text(json.dumps(panel,indent=2),encoding="utf8")
    checksum=hashlib.sha256((OUT/"split.json").read_bytes()).hexdigest()
    labels=Counter(r["label"] for r in split); strata=Counter(r["stratum"] for r in split)
    natural_pos=sum(r["label"]=="include" and r["stratum"]=="natural" for r in split)
    write("V3_DATASET_CARD.md",f"""# 独立评测集

冻结 {len(split)} 篇，来自 {len(set(r['review'] for r in split))} 个未用于 V2 的诊断准确性综述主题。参考纳入 {labels['include']}，参考排除 {labels['exclude']}。自然抽样保留 {strata['natural']} 篇，其中 {natural_pos} 篇纳入。其余根据阳性富集抽取，整体比例不代表日常检索结果。

CLEF TAR 2019 Task 2 的摘要阶段 abs qrels 来源于综述筛选记录重建。全文最终纳入标签未参与评分。记录需有 PubMed 摘要。固定种子 20261209，按 PMID、规范化标题、可提取 DOI 与 NCT/ISRCTN 注册号检查。缺少注册号的同试验伴随论文仍可能存在，按综述聚类报告区间。

公开划分文件 SHA-256 为 {checksum}。原文仅本地缓存，审查包保留标识、标签和程序。运行 python -m evaluation.v3_data 可重建面板。固定 CLEF 提交和授权见 [V2 数据来源](DATASET_CARD.md) 和 [CLEF 原仓库](https://github.com/CLEF-TAR/tar/tree/dbc13d02bb3e2f8ebc90e62ff47f5eb591e5ca20)。
""")
    spend=f"V3 发起 {cost['requests']} 次请求尝试，返回用量合计 {cost['input']:,} 输入和 {cost['output']:,} 输出 Token。已知用量估算 ¥{cost['v3_known']:.7f}，{cost['unknown']} 次缺用量或在结算前的请求预留 ¥{cost['v3_unknown_reserve']:.7f}。V2 已知 ¥{cost['v2_known']:.7f}，未知预留 ¥{cost['v2_unknown_reserve']:.7f}。累计 30 元剩余 ¥{cost['cumulative_remaining']:.7f}，V3 新增 20 元与总上限同时约束，仍可使用 ¥{cost['remaining']:.7f}。账单未核对。"
    write("V3_COST_REPORT.md","# 费用与预算\n\n"+spend+"\n\n使用北京 qwen-plus-2025-12-01 非思考模式，预留按输入每百万 ¥0.8、输出每百万 ¥2，未确认的优惠及账单减免不计入估算。每次发出前在 SQLite 单事务中核对两个限额。[官方模型价格](https://help.aliyun.com/zh/model-studio/qwen-plus)")
    state="完整" if complete else "阶段性，仍有未运行的正式样本"
    write("V3_EVALUATION_REPORT.md",f"""# V3 实验结果

当前状态为{state}。每种方案计划处理相同的 {len(split)} 篇文献，合计已获得 {sum(g['n'] for g in formal)} 次正式终态。以下比例使用各组已尝试的全部样本，含失败、待定。转人工比例直接读取 SQLite 复核队列；通过初筛的文献另计。

{table(formal)}

## 开发集选择

{table(development)}

D 冻结为 {result['D']}。选择规则先比较正确纳入数，再比较分类正确数、审核量和时长。开发集只含 25 篇，结果有抽样波动。开发期间受控 Agent 首版读取 SDK 返回位置有误，该批结果保存在 dev 阶段，修正后四组结果保存在 dev_fixed。

## 配对与重复

同数据集配对召回差异和综述聚类 Bootstrap 区间见 evaluation/v3/results.json 的 paired，逐主题和自然比例子集见 groups。每第 10 篇抽取一篇重复，两轮一致情况为 {result['stability']}。直接模型无工具参数解析指标。原始成功、修复后成功、失败、转人工、证据索引、单篇时延与成本可按 run ID 复核。人工证据语义支持率待真实用户复核。

V2 原测试为干预类综述，本轮是未见过的诊断类综述。V2 与 V3 跨集绝对分数仅作历史展示；A、B、C2、D 的相对表现用本轮同集结果解释。
""")
    ab_counts=Counter((r["module"],r["enabled"],r.get("outcome",str(r.get("first_item_calls")))) for r in ablate)
    write("V3_ABLATION_REPORT.md",f"""# Harness 消融与开发对照

20 个真实开发样本通过受控管线重放各自的 Qwen 工具响应，分别注入格式、Schema 和片段边界故障，一次只关闭一项校验。模型传输使用已保存返回，新增模型费用 0。关闭检查点的对照仅在临时数据库清空第一次中断留下的逐篇行，使用相同生产 Workflow 恢复。结果如下。

{chr(10).join(f'- {k[0]} · 开关 {k[1]} · 观察 {k[2]} · {n} 次' for k,n in ab_counts.items())}

真实工具可用性与强制选择的同样本比较见下表。各探针共用已读取文献的固定消息前缀，仅调用一次提交阶段。上下文对照另用实际 LangChain 基础 Agent 和 Deep Agents 的完整执行路径，最小上下文组 {minimal.get('n',0)} 篇，验证成功 {minimal.get('validated',0)}。自适应复核、全部复核与一次判断的真实开发成本和召回见 V3_EVALUATION_REPORT.md。此设计的统计单位为文献，重复运行含模型随机性。

{root_text}
""")
    supplement("ROOT_CAUSE_REPORT.md",root_text+"\n\n91 个错误均发生在参数字符串末尾。历史请求体缺失，无法区分服务端生成与编码层原因。V3 保存实际请求字段及工具 Schema，消息正文保留哈希和长度。历史 ZIP 与工作区 v2_data.py 的字节差异已验证仅来自行尾。压缩包哈希 7ceeb60c9d8051405a8d0ebfad7d2d58909f93c0d9fbb3d6c2135c0a58d3ca36，规范化 CRLF 后两者相等。")
    mode="待正式实验完成"
    if complete:
        # Product choice is a retrospective trade-off; no further test-set tuning.
        preferred=[g for g in formal if g["failures"]<=.01 and g["review"]<=.35]
        best=max(preferred or formal,key=lambda g:(g["f1"] or 0,g["retained"] or 0,-g["review"],-g["per_document"]))
        mode=best["mode"]
        (OUT/"product.json").write_text(json.dumps(dict(mode=mode,model="qwen-plus-2025-12-01",
            rule="prefer observed failure <=1% and referral <=35%; highest F1 then retention then lower workload and cost",test_n=best["n"]),indent=2),encoding="utf8")
    write("V3_FINAL_DELIVERY_REPORT.md",f"""# MedEvidence-Agent V3

项目状态为{state}。产品推荐方案为 **{mode}**。正式面板冻结后保持相同代码、费用账本、模型版本以及独立主题。产品推荐根据真实运行后的结果综合取舍，未开展新一轮独立外部验证。

{table(formal)}

历史失败回放发现 91 次均缺失同一个末尾右花括号，补齐后 88 次通过全部校验，3 次因无来源片段被正确拒绝。25 篇开发对照中，扁平单条工具与阶段约束已接入真实 Deep Agents，受控管线支持可追踪的二阶段复核。100 篇 V2 工作台任务保留。人工证据支持性审核待用户完成。

{spend}

[原始根因](ROOT_CAUSE_REPORT.md) · [独立数据集](V3_DATASET_CARD.md) · [正式对照、开发与重复实验](V3_EVALUATION_REPORT.md) · [消融](V3_ABLATION_REPORT.md) · [费用](V3_COST_REPORT.md)。本机私有运行表和原始 Qwen 返回保存在 evaluation/private/v2/ledger.sqlite3。审计用逐篇记录、请求结构与失败定位保存在 evaluation/v3。Windows 双击 run-app.cmd，打开 /evaluation/v3。
""")
    supplement("RESUME_PROJECT.md",f"搭建可复现的医学文献初筛 Agent 评测与人工复核工作台，在 {len(split)} 篇独立 PubMed 文献上执行 {sum(g['n'] for g in formal)} 次四组正式筛选。通过原始工具参数回放定位 91 次结构化输出失败，单字符修复恢复 88 条合规判断，另外 3 条继续由证据校验拦截。")
    supplement("INTERVIEW_GUIDE.md","展示同一 PMID 在 A、B、C2、D 的真实执行记录。先说明证据定位的可验证范围，再解释工具参数缺少外层括号、双重预算预留、未知成本和实际人工复核队列。用已确认的人类标签计算语义支持率。")
    supplement("ARCHITECTURE_GUIDE.md","evidence/v3_screen.py 实现 C2 Deep Agents 与 D 受控调用；evaluation/v3_run.py 负责试验申领和复核入队；v3_resume.py 负责冻结校验与中断恢复；v2_transport.py 负责共享累计账本；v3_metrics.py 定义全样本分母；v3_views.py 实现按篇 Trace 和两步盲审。")
    supplement("DEMO_GUIDE.md","双击 run-app.cmd。正常案例从首页打开已保存百篇任务，展开摘要高亮，人工确认后可导出。受控恢复案例从首页打开三篇离线示例，点击模拟检索后中断，再点击继续初筛。评测中心可按 PMID 看真实请求和 Token。证据盲审先选独立标签并保存，再逐段确认是否支持模型结论。")
    print(state,mode,cost["v3_known"],flush=True)


if __name__=="__main__":main()

