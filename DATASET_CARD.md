# V2 公开筛选数据

**任务**是依据综述的题名摘要筛选标准决定是否进入全文评阅。采用 CLEF TAR 2019 官方 Task 2 **abs** qrels 的 0/1 作为公开任务参考，按 PMID 向 PubMed 获取相同标题、摘要段落及出版类型。三组仅接触原文与协议，不接触标签。CLEF 的参考部分由人工综述的纳入/排除文献清单重建；不能声称每一条阴性都是可追溯到原始双人独立阅读记录的人工金标准。全文 content qrels 不参与计分。[组织者的任务定义](https://clefehealth.imag.fr/clefehealth.imag.fr/index1833.html?page_id=173) · [原始数据与脚本](https://github.com/CLEF-TAR/tar/tree/dbc13d02bb3e2f8ebc90e62ff47f5eb591e5ca20)

| 候选 | 核实结果 | 用途 |
|---|---|---|
| Chan 等，Mendeley v1，CC BY 4.0 | 有题名、背景、目的、筛选标准与摘要。主库三分类通过综述清单近似重建；另有22篇综述的重建检索集。官方元数据成功读取，106 MB 手工检索分卷下载返回 HTTP 403。 | 本轮未混入。不能把作者论文合并全文与初筛排除的二分类指标直接与本实验比较。 |
| SYNERGY+，CC0 1.0 | 作者提供 synergy-dataset get 命令。OpenAlex ID、DOI、摘要和 label_included；作者定义标签为全文阶段之后的最终纳排。 | 仅作来源审查，可单独研究最终纳入预测。 |
| CLEF TAR 2019 | 锁定提交 dbc13d02bb3e2f8ebc90e62ff47f5eb591e5ca20，Task2 的 abs qrels 和对应 Task1 协议 XML。仓库声明 MIT。 | 本轮采用；仓库许可不授予对所有 PubMed 摘要与综述协议的无限再发布权。 |

来源：[Mendeley](https://data.mendeley.com/datasets/7sgmg89zb6/1) · [配套论文](https://doi.org/10.1017/rsm.2025.1) · [SYNERGY 字段与许可](https://github.com/asreview/synergy-dataset#datasets-and-variables)。

## 划分与可重复性

evaluation/v2_data.py 使用种子 20261208。开发为五个诊断综述，每个20篇，合计30纳入、70排除；测试为六个干预综述，每个50篇，合计92纳入、208排除。开发与测试同时存在主题与任务类型分布转移。先按主题随机抽取一部分，再富集阳性，不应把整体类别比例当成检索现场比例。排除无可用摘要及重复记录后，自然抽样子集开发46篇（1阳性），测试140篇（9阳性）。分层报告随结果 JSON 提供。

固定面板 evaluation/v2-split.json 保存 PMID、综述、分层、参考标签及50篇重复实验标记。检查跨集合无重复 PMID、规范化标题与非空 DOI。无法仅靠这些标识排除相同临床试验的不同伴随论文。原有40篇的 PMID 不在正式400篇中。PubMed 版本日后可能修改，复跑应核对冻结语料指纹。私有原文缓存与原始协议仅在本机使用。

## 独立盲审

从原40篇中按炎症、血清、血糖、HbA1c、代谢、血脂、血压等临床特征选取20篇，样本列表见 evaluation/v2-blind-review.json。评测工作台提供盲审入口，页面默认显示原文、方案和人工选择，不展示模型候选判断。此组未经人工确认的记录不参与正式指标。
