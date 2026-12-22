"""The website and live acceptance CLI share one frozen engine and both budget limits."""
from contextlib import contextmanager
import uuid
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from time import sleep

import httpx
from langchain_openai import ChatOpenAI
from langsmith import tracing_context
from evidence.qwen import BASE_URL
from evidence.deepseek import BudgetTransport
from openai import RateLimitError
from evidence.b_screen import screen_one
from evaluation.v2_transport import DB, MODEL, LedgerTransport, connect, initialize


class ProductProvider:
    model=MODEL

    def __init__(self,secret,budget,emit,workspace_id=None):
        if workspace_id:
            raise ValueError("V3 固定评测使用北京公共接入点。")
        self.mode="B"
        self.key=secret
        self.budget=budget
        budget.model=MODEL
        if not DB.is_file():raise ValueError("缺少原项目累计费用账本，请从原项目目录运行实时任务。")
        initialize()
        self.inner=LedgerTransport("v3/product/preflight/"+uuid.uuid4().hex)
        self.listener=emit
        self.task_emit=None
        self.pmid=None

        def event(name,**fields):
            if self.pmid:fields.setdefault("pmid",self.pmid)
            self.listener(name,**fields)
            if self.task_emit:self.task_emit(name,**fields)
        self.event=event
        self.client=httpx.Client(transport=BudgetTransport(budget,event,self.inner,secret=secret,continue_on_429=True,
            request_policy=lambda request,data: str(request.url)==BASE_URL+"/chat/completions" and data.get("model")==MODEL and data.get("enable_thinking") is False),
            timeout=40,trust_env=False)

    def chat(self,max_tokens=512):
        return ChatOpenAI(model=MODEL,base_url=BASE_URL,api_key=self.key,http_client=self.client,max_retries=0,
            timeout=40,temperature=0,streaming=False,stream_usage=False,use_responses_api=False,
            extra_body={"enable_thinking":False,"max_tokens":max_tokens})

    @contextmanager
    def task_trace(self,run_id,emit):
        self.task_emit=emit
        self.inner.guard=getattr(emit,"check_dispatch",None)
        self.run=run_id
        try:yield
        finally:self.task_emit=None;self.inner.guard=None

    def screen_record(self,record,criteria):
        self.inner.run="v3/product/"+self.run+"/"+record["id"]
        self.pmid=record["id"]
        events=[]
        try:
            if self._has_unsettled_request():
                return self._referral(record, events, "UnsettledRequest")
            return self._screen(record,criteria,events)
        except (ValueError, RateLimitError) as error:
            if self.budget.halted:
                raise
            return self._referral(record, events, type(error).__name__)

    def _has_unsettled_request(self):
        with connect() as ledger:
            return ledger.execute(
                "select 1 from requests where run=? and estimate is null "
                "and (status is null or status!=429)",
                (self.inner.run,),
            ).fetchone() is not None

    def _referral(self,record,events,error):
        self.event("screening_referred",status="failed")
        return [dict(record,decision="uncertain",reason="自动初筛未完成，已转人工复核。",
            ai_status="failed",validation_status="not_passed",evidence=[],passage_indices=[],
            location_verified=False,v3_mode=self.mode,v3_events=events,validation_error=error)]

    def _screen(self,record,scope,events):
        model=self.chat()

        def invoke(tool,messages):
            bound=model.bind_tools([tool],tool_choice=tool["function"]["name"])
            try:
                return bound.invoke(messages)
            except RateLimitError as error:
                if self.budget.halted:
                    raise
                wait=retry_delay(error.response.headers.get("Retry-After"))
                if wait is None:
                    raise
                self.event("screening_retry_scheduled",status="rate_limited")
                sleep(wait)
                # BudgetTransport and LedgerTransport both reserve again. The ledger checks task cancellation.
                return bound.invoke(messages)

        with tracing_context(enabled=False):
            result=screen_one(record,scope,invoke,events,self.event)
        self.event("evidence_validation_passed",row_count=1,index_count=len(result["evidence"]))
        result.update(v3_mode=self.mode,v3_events=events,ai_status="validated",validation_status="passed")
        return [result]


def retry_delay(value):
    """One retry at most. A long provider wait transfers the paper to review."""
    if not value:
        return 2.0
    try:
        try:
            seconds = float(value)
        except ValueError:
            timestamp = parsedate_to_datetime(value)
            seconds = (timestamp - datetime.now(timezone.utc)).total_seconds()
    except (ValueError, TypeError, OverflowError):
        return None
    return max(1.0, seconds) if -86400 <= seconds <= 8.0 else None
