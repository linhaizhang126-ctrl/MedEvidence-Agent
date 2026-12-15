# 第三方来源与许可 · Third-party notices

- 冻结 V2/V3 使用 CLEF TAR 2019 Task 2 摘要筛选参考标签。固定提交为 `dbc13d02bb3e2f8ebc90e62ff47f5eb591e5ca20`，上游仓库 MIT。派生划分包含 PMID、参考标签与识别字段，[MIT 原文和上游版权](licenses/CLEF-TAR-MIT.txt)随仓保存。原始 qrels、XML 和完整语料留在取得授权的环境。[CLEF TAR](https://github.com/CLEF-TAR/tar/tree/dbc13d02bb3e2f8ebc90e62ff47f5eb591e5ca20)
- NLM 的发布说明区分书目数据和原出版方可能享有版权的摘要。当前候选仅保留公开识别字段、统计、预测及脱敏回放结果。离线工作台三条文献系合成夹具。[NLM 数据条款](https://www.nlm.nih.gov/databases/download/terms_and_conditions.html)
- Deep Agents 0.7.44、LangGraph 1.2.25、langchain-openai 1.8.6 与 Pydantic 2.14.4 的封版记录为 MIT。OpenAI SDK 3.63.0 为 Apache-2.0。HTTPX 0.29.0、Flask 3.1.3 和 python-dotenv 1.2.4 为 BSD-3-Clause。依赖由 pip 安装，当前没有打包依赖源码。[Deep Agents](https://github.com/langchain-ai/deepagents) · [LangGraph](https://github.com/langchain-ai/langgraph) · [OpenAI SDK](https://github.com/openai/openai-python)
- Qwen Plus 与 DeepSeek 接口属于受各自服务条款约束的真实模型路径。当前离线演示使用合成输入及模拟工具；真实调用与账单估算属于已冻结实验。[百炼](https://help.aliyun.com/zh/model-studio/) · [DeepSeek API](https://api-docs.deepseek.com/)
- 早期历史视图仅保留 PMID、参考标签状态、摘要指纹和合成故障计数等字段。完整摘要、旧请求、HTTP 请求标识、回放参数与任务库分开保存在原环境。项目自身许可待权利人确认。

The MIT grant applies to original code that the copyright holder is authorized to license. Third-party code, data, models, images and other materials remain under their respective terms. See THIRD_PARTY.md.
