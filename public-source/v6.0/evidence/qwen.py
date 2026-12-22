"""Beijing DashScope adapter using the shared HTTP budget and diagnostics."""

from contextlib import contextmanager
from contextvars import ContextVar
import re
import os
from pathlib import Path
from dotenv import dotenv_values

import httpx
from langchain_openai import ChatOpenAI

from .deepseek import Budget, BudgetTransport

MODEL = "qwen-plus"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
PRICE_URL = "https://help.aliyun.com/zh/model-studio/qwen-plus"
RATES = (800, 800, 2000)  # Beijing non-thinking <=128k, reserve at uncached rates.


def create_budget(fen=200, *, basic_only=False):
    if not 1 <= fen <= 200:
        raise ValueError("预算需在 ¥0.01–¥2.00。")
    return Budget(max_requests=1 if basic_only else 40,
                  max_input=10_000 if basic_only else 500_000,
                  max_output=32 if basic_only else 30_000,
                  max_cost_fen=fen, rates=RATES, model=MODEL, provider="DashScope", price_source=PRICE_URL)


def workspace_base_url(workspace_id=None):
    if workspace_id is None:
        return BASE_URL
    if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", workspace_id):
        raise ValueError("请输入百炼控制台的工作空间 ID。")
    return f"https://{workspace_id}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"


def request_policy(request, data, base_url=BASE_URL):
    return (str(request.url) == base_url + "/chat/completions" and data.get("model") == MODEL
            and data.get("enable_thinking") is False and "thinking" not in data
            and len(request.content) + 4096 <= 128_000)


ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def configured_key(workspace_id=None):
    file_values = dotenv_values(ENV_FILE, encoding="utf-8-sig", interpolate=False)
    def value(name, default=""):
        return os.environ.get(name, file_values.get(name, default) or "").strip()

    url = value("OPENAI_BASE_URL", BASE_URL).rstrip("/")
    if (value("EVIDENCE_PROVIDER", "qwen").lower() != "qwen"
            or value("EVIDENCE_MODEL", MODEL) != MODEL
            or url not in {BASE_URL, workspace_base_url(workspace_id)}):
        raise ValueError("Qwen 配置冲突。请检查 .env 和优先级更高的进程变量 EVIDENCE_PROVIDER、EVIDENCE_MODEL、OPENAI_BASE_URL。")
    key = value("DASHSCOPE_API_KEY")
    if not key:
        raise ValueError("需要配置模型密钥。请双击 setup-config.cmd，填写 DASHSCOPE_API_KEY 后保存。")
    return key


class Qwen:
    model = MODEL

    def __init__(self, secret, budget, emit, inner=None, *, workspace_id=None):
        self.secret = secret
        self.budget = budget
        self.base_url = workspace_base_url(workspace_id)
        self._task_trace = ContextVar("qwen_task_trace", default=None)

        def trace_request(event, **fields):
            task = self._task_trace.get()
            if task is None:
                emit(event, **fields)
            else:
                run_id, task_trace = task
                emit(event, run_id=run_id, **fields)
                task_trace(event, **fields)

        def check_dispatch(request):
            task = self._task_trace.get()
            if task:
                guard = getattr(task[1], "check_dispatch", None)
                if guard:
                    guard(request)

        self.client = httpx.Client(
            transport=BudgetTransport(
                budget, trace_request, inner, secret=secret, before_send=check_dispatch,
                request_policy=lambda request, data: request_policy(request, data, self.base_url),
            ),
            timeout=30, follow_redirects=False, trust_env=False,
        )

    @contextmanager
    def task_trace(self, run_id, emit):
        token = self._task_trace.set((run_id, emit))
        try:
            yield
        finally:
            self._task_trace.reset(token)

    def chat(self, max_tokens=1024):
        return ChatOpenAI(
            model=MODEL, base_url=self.base_url, api_key=self.secret, timeout=30, max_retries=0,
            use_responses_api=False, http_client=self.client, streaming=False, stream_usage=False,
            extra_body={"enable_thinking": False, "max_tokens": max_tokens},
        )
