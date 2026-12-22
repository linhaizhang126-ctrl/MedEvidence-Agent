# V6.0 core source excerpt / 核心源码公开摘录

Source: original local V6.0.0 release, commit `4c491f2`. This directory contains 34 selected original Python source and test files. The existing runnable V3.1 root remains unchanged. This is a source review snapshot, not an independently runnable distribution; missing app entrypoint, templates, dependencies, datasets and fixtures are intentional. The original complete local release passed 219 tests; the excerpt was syntax-checked, not subjected to that full regression suite.

## Code navigation / 源码导航

| Component | Files |
| --- | --- |
| Controlled screening, structured criteria, evidence validation | [b_screen.py](evidence/b_screen.py), [v4_screen.py](evidence/v4_screen.py), [screening.py](evidence/screening.py), [citations.py](evidence/citations.py) |
| Agent execution, task recovery | [workflow.py](evidence/workflow.py), [task_queue.py](evidence/task_queue.py), [worker.py](evidence/worker.py), [execution_policy.py](evidence/execution_policy.py) |
| Human feedback and review | [feedback.py](evidence/feedback.py), [team.py](evidence/team.py) |
| Tool governance and MCP | [tool_registry.py](evidence/tool_registry.py), [mcp_server.py](evidence/mcp_server.py) |
| Observability and diagnostic classification | [telemetry.py](evidence/telemetry.py), [trace.py](evidence/trace.py), [fault_attribution.py](evidence/fault_attribution.py) |
| Retrieval and metrics | [baselines.py](evaluation/v4/baselines.py), [pubmed.py](evaluation/v4/pubmed.py), [metrics.py](evaluation/v4/metrics.py) |
| Selected regression test sources | [tests](tests) |

实验与基线、数据划分及适用范围见[仓库主页](../../README.md)。V5.6 独立验证仅覆盖一个主题；主动学习为任务级可选功能，默认仍为 BM25。语义复查保持实验状态。

No complete ZIP, weights, credentials, private task/cooperation databases, shared cost ledger, raw per-record evaluation results or abstracts are included. Files retain original source contents. See [third-party sources](../../THIRD_PARTY.md) and repository license.
