# 独立评测集

冻结 500 篇，来自 10 个未用于 V2 的诊断准确性综述主题。参考纳入 213，参考排除 287。自然抽样保留 278 篇，其中 19 篇纳入。其余根据阳性富集抽取，整体比例不代表日常检索结果。

CLEF TAR 2019 Task 2 的摘要阶段 abs qrels 来源于综述筛选记录重建。全文最终纳入标签未参与评分。记录需有 PubMed 摘要。固定种子 20261209，按 PMID、规范化标题、可提取 DOI 与 NCT/ISRCTN 注册号检查。缺少注册号的同试验伴随论文仍可能存在，按综述聚类报告区间。

公开划分文件 SHA-256 为 05eb0e62bc05210c6e94689588faaba4c1dfa6cdacdab5364fea68ff608b14cf。原文仅本地缓存，审查包保留标识、标签和程序。运行 python -m evaluation.v3_data 可重建面板。固定 CLEF 提交和授权见 [V2 数据来源](DATASET_CARD.md) 和 [CLEF 原仓库](https://github.com/CLEF-TAR/tar/tree/dbc13d02bb3e2f8ebc90e62ff47f5eb591e5ca20)。
