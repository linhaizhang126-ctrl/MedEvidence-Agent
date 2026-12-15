# 复现与离线演示 · Reproduction

在发布副本根目录运行。封版本机验证 Python 3.14.0。安装依赖首次需联网或使用本机 wheel 缓存。离线演示无需 API 密钥。

```powershell
py -3.14 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt pytest
& $python -m pip check
& $python app.py
```

访问 http://127.0.0.1:8765/，点「演示故障恢复」，在「待初筛」恢复，核对三条合成文献。按页内审核三条结果后下载 CSV。默认运行库由 Flask 在当前副本的 `instance/` 下建立。演示可用留空的 API 环境变量运行。工作台「V3 评测中心」读取冻结结果，可切换总体、自然和富集分层。

```powershell
& $python -m pytest -q
```

真实任务入口依赖原项目的本地任务库。公开候选副本提供合成故障演示及冻结评测摘要。历史 91 次回放可查看脱敏结果。复跑回放本身需要另有权限的本地参数文件；V3.1 封版原始验收为 139 项。复核正式 V2/V3 实验需按数据卡自行获得数据并另行授权真实 API 使用。发布副本的盲审原文需由操作者按来源重建，V2 部分历史明细入口需要相应数据。

For offline review, choose the failure-recovery demo first. The three fixtures are synthetic. Historical tables use frozen data; live screening is a separate operation.

## 公开复现范围 · Public reproduction scope

公开版保留真实历史评测汇总和逐篇预测。两份失败或回放材料只提供结果字段。精确回放需要取得授权的本地原始参数。真实任务库、盲审摘要和部分历史明细需要依数据卡从来源取得适用许可，正式评测另需 API 授权。

The release includes historical aggregate metrics and per-document predictions. Failure and repair records expose outcome fields. Exact replay requires authorized local copies of the original arguments. Live data, blinded source abstracts and selected historical details require access through the data-card sources. Full live evaluations also require separate API authorization.
