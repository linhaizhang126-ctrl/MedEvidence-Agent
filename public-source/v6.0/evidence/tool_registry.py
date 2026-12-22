"""Explicit tool contracts. Tool input never determines the caller's authority."""

from dataclasses import dataclass, field
from time import monotonic
from typing import Annotated, Callable

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .citations import quote_at
from .execution_policy import ACTIVE, TOOL_DEADLINE
from .telemetry import fail, span
from .screening import Decision, validate_decisions
from .sources import _request, parse_articles
from evaluation.v4.pubmed import search
from evaluation.v4.baselines import bm25_scores


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SearchInput(Contract):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]
    limit: int = Field(default=10, ge=1, le=20)


PMID = Annotated[str, StringConstraints(pattern=r"^[0-9]{1,12}$")]


class SearchHit(Contract):
    pmid: PMID
    position: int


class SearchOutput(Contract):
    count: int
    records: list[SearchHit]


class FetchInput(Contract):
    pmids: list[PMID] = Field(min_length=1, max_length=10)


class Passage(Contract):
    label: str
    text: str


class Article(Contract):
    id: str
    title: str
    url: str
    passages: list[Passage]


class FetchOutput(Contract):
    articles: list[Article]
    missing: list[PMID]


class TextDocument(Contract):
    id: Annotated[str, StringConstraints(min_length=1, max_length=60)]
    text: Annotated[str, StringConstraints(max_length=4000)]


class RankInput(Contract):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]
    documents: list[TextDocument] = Field(min_length=1, max_length=50)


class Score(Contract):
    id: str
    score: float


class RankOutput(Contract):
    ordered: list[Score]


class VerifyInput(Contract):
    passages: list[Annotated[str, StringConstraints(max_length=4000)]] = Field(max_length=40)
    index: int = Field(ge=0)
    quote: Annotated[str, StringConstraints(min_length=1, max_length=400)]


class Verified(Contract):
    verified: bool


class Empty(Contract):
    pass


class Records(Contract):
    records: list[dict]


class ScreenInput(Contract):
    decision: Decision


class Suggestion(Contract):
    rows: list[dict]


class ToolDenied(RuntimeError):
    pass


@dataclass(frozen=True)
class Caller:
    role: str
    scope: str
    task: object = None
    audit: Callable = field(default=lambda item: None, repr=False)


@dataclass(frozen=True)
class Spec:
    name: str
    input: type[Contract]
    output: type[Contract]
    handler: Callable
    role: str = "public"
    scope: str = "public"
    risk: str = "low"
    timeout: float = 2
    retries: int = 0
    write: bool = False
    paid: bool = False
    version: str = "1.0"


class Registry:
    def __init__(self, specs):
        self.specs = {spec.name: spec for spec in specs}
        if len(self.specs) != len(specs) or any(spec.retries or spec.paid for spec in specs):
            raise ValueError("Duplicate tool or unsupported retry/paid capability")

    def call(self, name, arguments, caller):
        with span("tool.call", attrs={"tool.name": name if name in self.specs else "unregistered"}) as active:
            return self.invoke(name, arguments, caller, active)

    def invoke(self, name, arguments, caller, active):
        started = monotonic()
        spec = self.specs.get(name)
        outcome = "denied"
        token = None
        try:
            if not spec or (caller.role, caller.scope) != (spec.role, spec.scope):
                fail(active, "tool_selection" if not spec else "permission")
                raise ToolDenied("tool unavailable in this scope")
            outcome = "invalid_input"
            arguments = spec.input.model_validate(arguments)
            outcome = "denied"
            if ACTIVE.get():
                ACTIVE.get().tool()
            previous = TOOL_DEADLINE.get()
            deadline = started + spec.timeout
            token = TOOL_DEADLINE.set(min(deadline, previous) if previous is not None else deadline)
            outcome = "failed"
            result = spec.handler(arguments, caller)
            if monotonic() >= TOOL_DEADLINE.get():
                outcome = "timeout"
                raise TimeoutError("tool deadline exceeded")
            result = spec.output.model_validate(result).model_dump()
            outcome = "ok"
            return result
        except TimeoutError:
            outcome = "timeout"
            raise
        except ValueError:
            if outcome == "invalid_input":
                fail(active, "tool_parameters")
            raise
        finally:
            if token is not None:
                TOOL_DEADLINE.reset(token)
            caller.audit({"name": spec.name if spec else "unregistered",
                          "version": spec.version if spec else None,
                          "status": outcome, "elapsed_ms": round((monotonic() - started) * 1000, 3)})


class ScreeningTools:
    """Request-local capability for a single paper, with read before suggest."""

    def __init__(self, record):
        self.record = record
        self.read = False


def hits(params, caller):
    result = search(params.query, limit=params.limit, page_size=params.limit, fetch_abstracts=False)
    return {"count": result["total_count"], "records": [
        {"pmid": row["pmid"], "position": row["position"]} for row in result["records"]]}


def fetch(params, caller):
    ids = list(dict.fromkeys(params.pmids))
    xml = _request("efetch.fcgi", id=",".join(ids), retmode="xml")
    found = {row["id"]: row for row in parse_articles(xml) if row["id"] in ids}
    return {"articles": [{key: found[pmid][key] for key in ("id", "title", "url", "passages")}
                         for pmid in ids if pmid in found],
            "missing": [pmid for pmid in ids if pmid not in found]}


def rank(params, caller):
    documents = {doc.id: doc.text for doc in params.documents}
    if len(documents) != len(params.documents):
        raise ValueError("duplicate document id")
    scores = bm25_scores(params.query, documents)
    return {"ordered": [{"id": rid, "score": scores[rid]}
                        for rid in sorted(scores, key=lambda rid: (-scores[rid], rid))]}


def verify(params, caller):
    return {"verified": quote_at([{"text": text} for text in params.passages], params.index, params.quote)}


def read(params, caller):
    if not isinstance(caller.task, ScreeningTools):
        raise ToolDenied("no active paper")
    caller.task.read = True
    return {"records": [caller.task.record]}


def suggest(params, caller):
    if not isinstance(caller.task, ScreeningTools) or not caller.task.read:
        raise ToolDenied("read the active paper first")
    return {"rows": validate_decisions([caller.task.record], [params.decision])}


PUBLIC = [
    Spec("search_pubmed", SearchInput, SearchOutput, hits, risk="external_read", timeout=12),
    Spec("fetch_articles", FetchInput, FetchOutput, fetch, risk="external_read", timeout=12),
    Spec("rank_articles", RankInput, RankOutput, rank),
    Spec("verify_evidence", VerifyInput, Verified, verify),
]
TASK = [
    Spec("read_records", Empty, Records, read, role="agent", scope="task", risk="private_read"),
    Spec("submit_decisions", ScreenInput, Suggestion, suggest, role="agent", scope="task", risk="suggestion"),
]
REGISTRY = Registry(PUBLIC + TASK)
