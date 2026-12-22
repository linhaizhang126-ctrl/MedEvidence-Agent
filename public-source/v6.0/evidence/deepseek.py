"""Explicit DeepSeek adapter and synchronous guard at the HTTP send boundary."""

import json
import os
import socket
from contextlib import suppress
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter

import httpx
from langchain_openai import ChatOpenAI
from .http_diagnostics import BODY_LIMIT, summarize_http_response

MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
PRICE_URL = "https://api-docs.deepseek.com/zh-cn/quick_start/pricing/"
# Rate units are nano-CNY per token. Keep the legacy CNY card for earlier modes.
LEGACY_CNY_RATES = (2000, 40, 8000)
USD_PEAK_PRICE_URL = "https://api-docs.deepseek.com/quick_start/pricing/"
# USD 0.30 / 0.006 / 1.20 per million tokens, reserved at 8 CNY/USD.
USD_PEAK_RESERVE_RATES = (2400, 48, 9600)


class BudgetExceeded(RuntimeError):
    pass


def _nonnegative(value):
    return value if type(value) is int and value >= 0 else None


def _cost(rates, input_tokens, output_tokens, cache_hits=0):
    input_rate, cache_rate, output_rate = rates
    return (input_tokens - cache_hits) * input_rate + cache_hits * cache_rate + output_tokens * output_rate


def _failure_kind(error, response):
    if response is not None:
        return "response_read_error"
    if isinstance(error, httpx.RemoteProtocolError):
        return "remote_protocol_error"
    if isinstance(error, httpx.ReadTimeout):
        return "read_timeout"
    if isinstance(error, httpx.ConnectTimeout):
        return "connect_timeout"
    cause = error
    for _ in range(5):
        if isinstance(cause, socket.gaierror):
            return "dns_error"
        if cause is None:
            break
        cause = cause.__cause__ or cause.__context__
    return "connect_error" if isinstance(error, httpx.ConnectError) else "unknown"


@dataclass
class Budget:
    max_requests: int = 10
    max_input: int = 100_000
    max_output: int = 12_000
    max_cost_fen: int = 50
    rates: tuple[int, int, int] = LEGACY_CNY_RATES
    price_source: str = PRICE_URL
    provider: str = "DeepSeek"
    model: str = MODEL
    requests: int = 0
    reserved_input: int = 0
    reserved_output: int = 0
    reserved_cost: int = 0  # nano-CNY
    usage: list = field(default_factory=list)
    response_models: set = field(default_factory=set)
    halted: bool = False
    limit_rule: str | None = None
    lock: Lock = field(default_factory=Lock, repr=False)

    def reserve(self, estimated_input, max_output):
        cost = _cost(self.rates, estimated_input, max_output)
        for blocked, rule in (
            (self.halted, "previous_request_unsettled"),
            (self.requests >= self.max_requests, "request_count"),
            (self.reserved_input + estimated_input > self.max_input, "input_tokens"),
            (self.reserved_output + max_output > self.max_output, "output_tokens"),
            (self.reserved_cost + cost > self.max_cost_fen * 10_000_000, "cost_cny"),
        ):
            if blocked:
                self.limit_rule = rule
                raise BudgetExceeded(rule)
        self.requests += 1
        self.reserved_input += estimated_input
        self.reserved_output += max_output
        self.reserved_cost += cost
        return self.requests

    @property
    def reserved_cost_cny(self):
        return self.reserved_cost / 1_000_000_000

    def report(self):
        complete = len(self.usage) == self.requests and all(
            entry["input_tokens"] is not None and entry["output_tokens"] is not None for entry in self.usage
        )
        input_tokens = sum(entry["input_tokens"] for entry in self.usage) if complete else None
        output_tokens = sum(entry["output_tokens"] for entry in self.usage) if complete else None
        cache_known = complete and all(entry["cache_hit_tokens"] is not None for entry in self.usage)
        cache_hits = sum(entry["cache_hit_tokens"] for entry in self.usage) if cache_known and self.requests else None
        totals_known = complete and all(entry["total_tokens"] is not None for entry in self.usage)
        return {
            "provider": self.provider, "model": self.model, "price_source": self.price_source, "request_count": self.requests,
            "input_tokens": input_tokens, "output_tokens": output_tokens, "cache_hit_tokens": cache_hits,
            "total_tokens": sum(entry["total_tokens"] for entry in self.usage) if totals_known else None,
            "response_models": sorted(self.response_models),
            "estimated_cost_cny": (_cost(self.rates, input_tokens, output_tokens, cache_hits or 0) / 1_000_000_000
                                   if complete else None),
            "reserved_cost_cny": self.reserved_cost_cny, "usage_complete": complete and self.requests > 0,
            "budget_limit_reached": self.limit_rule is not None, "last_budget_rule": self.limit_rule,
            "observations": self.usage,
            "actual_bill_verified": False, "actual_bill_cny": None,
        }


def deepseek_request(request, data):
    return (str(request.url) == BASE_URL + "/chat/completions" and data.get("model") == MODEL
            and data.get("thinking") == {"type": "disabled"})


class BudgetTransport(httpx.BaseTransport):
    def __init__(self, budget, emit, inner=None, *, secret=None, continue_on_400=False,
                 request_policy=deepseek_request, before_send=None, continue_on_429=False):
        self.budget = budget
        self.emit = emit
        self.inner = inner if inner is not None else httpx.HTTPTransport(retries=0)
        self._redaction_secret = secret
        self._continue_on_400 = continue_on_400
        self._continue_on_429 = continue_on_429
        self._request_policy = request_policy
        self.before_send = before_send

    def close(self):
        self.inner.close()

    def handle_request(self, request):
        with self.budget.lock:
            return self._send(request)

    def _send(self, request):
        from . import telemetry as otel

        body = request.read()
        data = json.loads(body)
        max_output = data.get("max_tokens")
        valid = (
            request.method == "POST" and self._request_policy(request, data)
            and not data.get("stream") and data.get("n", 1) == 1
            and "max_completion_tokens" not in data and "reasoning_effort" not in data
            and type(max_output) is int and 1 <= max_output <= 1024
        )
        if not valid:
            self.budget.limit_rule = "request_contract"
            self.emit("budget_exceeded", model=self.budget.model, budget_rule="request_contract")
            raise BudgetExceeded("request_contract")
        # Entire transmitted JSON, including tool schemas, plus framing headroom.
        if self.before_send is not None:
            self.before_send(request)
        estimated_input = len(body) + 4096
        try:
            sequence = self.budget.reserve(estimated_input, max_output)
        except BudgetExceeded as error:
            self.emit("budget_exceeded", model=self.budget.model, budget_rule=str(error))
            if self.budget.halted:
                with otel.span("budget.blocked") as blocked:
                    otel.fail(blocked, "cost_unknown")
            raise
        start = perf_counter()
        self.emit("model_request_started", model=self.budget.model, model_call=sequence, input_estimate=estimated_input,
                  output_limit=max_output, reserved_cost_cny=self.budget.reserved_cost_cny)
        response = None
        transport_phase = None

        def observe_phase(name, info):
            nonlocal transport_phase
            if name in {"connection.connect_tcp.started", "connection.start_tls.started",
                        "http11.send_request_headers.started", "http11.send_request_body.complete",
                        "http11.receive_response_headers.started", "http11.receive_response_headers.complete"}:
                transport_phase = name

        if self.budget.provider == "DashScope":
            request.extensions["trace"] = observe_phase
        provider = "dashscope" if self.budget.provider == "DashScope" else "deepseek"
        try:
            with otel.span("gen_ai.chat", attrs={"gen_ai.operation.name": "chat", "gen_ai.provider.name": provider,
                                                "gen_ai.request.model": self.budget.model}) as traced:
                response = self.inner.handle_request(request)
                # HTTPX caches read bytes on the same response for the SDK downstream.
                response.read()
                if traced is not None:
                    if response.status_code == 429:
                        otel.fail(traced, "rate_limit")
                    elif response.is_error:
                        otel.fail(traced, "manual_analysis")
                    if not response.is_error:
                        with suppress(ValueError, RecursionError):
                            otel.usage(traced, response.json())
        except Exception as error:
            self.budget.halted = True
            if response is not None:
                with suppress(Exception):
                    response.close()
            with suppress(Exception):
                self.emit("model_request_failed", model=self.budget.model, model_call=sequence, error_type=type(error),
                          duration_ms=int((perf_counter() - start) * 1000),
                          transport_error_kind=_failure_kind(error, response),
                          transport_phase=transport_phase,
                          input_tokens=None, output_tokens=None, total_tokens=None, cache_hit_tokens=None,
                          **summarize_http_response(response, self._redaction_secret, body_available=False))
            raise
        diagnostics = summarize_http_response(response, self._redaction_secret)
        usage = {}
        if not response.is_error or len(response.content) <= BODY_LIMIT:
            try:
                payload = response.json()
                if isinstance(payload, dict):
                    reported = payload.get("model")
                    if reported == self.budget.model or (self.budget.model == MODEL and reported in (
                            "DeepSeek-V4.1-Flash-1017", "deepseek-v4.1-flash-1017")):
                        self.budget.response_models.add(reported)
                    if isinstance(payload.get("usage"), dict):
                        usage = payload["usage"]
            except (ValueError, RecursionError):
                pass
        counts = {
            "input_tokens": _nonnegative(usage.get("prompt_tokens")),
            "output_tokens": _nonnegative(usage.get("completion_tokens")),
            "total_tokens": _nonnegative(usage.get("total_tokens")),
            "cache_hit_tokens": _nonnegative(usage.get("prompt_cache_hit_tokens")),
        }
        if (counts["cache_hit_tokens"] is not None and
                (counts["input_tokens"] is None or counts["cache_hit_tokens"] > counts["input_tokens"])):
            counts["cache_hit_tokens"] = None
        self.budget.usage.append(counts)
        known_overrun = ((counts["input_tokens"] is not None and counts["input_tokens"] > estimated_input)
                         or (counts["output_tokens"] is not None and counts["output_tokens"] > max_output))
        may_continue = (self._continue_on_400 and response.status_code == 400) or (
            self._continue_on_429 and response.status_code == 429
        )
        self.budget.halted = known_overrun or (not may_continue and (
            response.is_error or counts["input_tokens"] is None or counts["output_tokens"] is None
        ))
        self.emit("model_response_received", model=self.budget.model, model_call=sequence,
                  duration_ms=int((perf_counter() - start) * 1000),
                  estimated_cost_cny=self.budget.report()["estimated_cost_cny"], **counts,
                  **diagnostics)
        return response


def model_client(budget, emit):
    if os.getenv("EVIDENCE_MODEL", "").strip() != MODEL:
        raise ValueError("DeepSeek 模型配置不匹配。")
    if os.getenv("OPENAI_BASE_URL", "").strip().rstrip("/") != BASE_URL:
        raise ValueError("请使用 DeepSeek 官方地址。")
    secret = os.getenv("OPENAI_API_KEY", "").strip()
    if not secret:
        raise ValueError("缺少本地 API 密钥。")
    return httpx.Client(transport=BudgetTransport(budget, emit, secret=secret), timeout=30,
                        follow_redirects=False, trust_env=False)


def chat_model(client, *, max_tokens=1024, api_key=None):
    return ChatOpenAI(
        model=MODEL, base_url=BASE_URL, timeout=30, max_retries=0,
        # ChatOpenAI maps its max_tokens option to OpenAI's max_completion_tokens.
        # DeepSeek Chat Completions documents max_tokens on the wire.
        extra_body={"thinking": {"type": "disabled"}, "max_tokens": max_tokens},
        use_responses_api=False, http_client=client,
        streaming=False, stream_usage=False,
        **({"api_key": api_key} if api_key is not None else {}),
    )
