import csv
import io
import sqlite3
from email.message import Message
from urllib.error import HTTPError

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.errors import GraphRecursionError
from pydantic import Field, ValidationError

from app import create_app
from evidence import sources
from evidence.screening import Decision, DemoChatModel, screen, validate_decisions
from evidence.sources import DEMO_SCOPE, parse_articles, retrieve
from evidence.workflow import Workflow, WorkflowError, export_csv


def test_deep_agents_demo_calls_screening_tools(monkeypatch):
    observed = set()
    original = DemoChatModel.bind_tools

    def capture(self, tools, **kwargs):
        observed.update(getattr(tool, "name", None) for tool in tools)
        return original(self, tools, **kwargs)

    monkeypatch.setattr(DemoChatModel, "bind_tools", capture)
    records = retrieve("demo", "")
    rows = screen(records, DEMO_SCOPE, DemoChatModel())
    assert observed == {"read_records", "submit_decisions"}
    assert [row["decision"] for row in rows] == ["include", "exclude", "uncertain"]
    assert rows[0]["evidence"] == records[0]["passages"]


def test_restart_resumes_without_retrieval(tmp_path, monkeypatch):
    db = tmp_path / "test.sqlite3"
    first = Workflow(db)
    run_id = first.create("demo")
    with pytest.raises(WorkflowError, match="模拟中断"):
        first.execute(run_id, simulate_interrupt=True)
    second = Workflow(db)
    assert second.get(run_id)["stage"] == "retrieved"

    def unexpected_retrieval(*args, **kwargs):
        pytest.fail("The resumed run should use saved records")

    monkeypatch.setattr("evidence.workflow.retrieve", unexpected_retrieval)
    screened = second.execute(run_id)
    with pytest.raises(WorkflowError):
        export_csv(screened)
    reviewed = second.review(run_id, {"DEMO-01": "include", "DEMO-02": "exclude", "DEMO-03": "exclude"})
    assert reviewed["stage"] == second.execute(run_id)["stage"] == "complete"
    exported = list(csv.DictReader(io.StringIO(export_csv(reviewed).decode("utf-8-sig"))))
    assert len(exported) == 3
    assert exported[2]["初筛"] == "待复核" and exported[2]["复核"] == "排除"


@pytest.mark.parametrize("bad_rows", [
    [],
    [{"record_id": "missing", "decision": "include", "reason": "test", "passage_indices": [0]}],
    [{"record_id": "DEMO-01", "decision": "include", "reason": "test", "passage_indices": [20]}],
    [{"record_id": "DEMO-01", "decision": "include", "reason": "test", "passage_indices": []}],
])
def test_invalid_evidence_is_rejected(bad_rows):
    with pytest.raises(ValueError):
        validate_decisions(retrieve("demo", "")[:1], [Decision(**row) for row in bad_rows])


def test_pubmed_xml_deduplicates_and_preserves_nested_text():
    article = """<PubmedArticle><MedlineCitation><PMID>12345</PMID><Article>
        <ArticleTitle>Example <i>title</i></ArticleTitle>
        <Abstract><AbstractText Label="METHODS">Test <i>methods</i> here.</AbstractText></Abstract>
        <PublicationTypeList><PublicationType>Randomized Controlled Trial</PublicationType></PublicationTypeList>
      </Article></MedlineCitation></PubmedArticle>"""
    first, = parse_articles("<PubmedArticleSet>" + article * 2 + "</PubmedArticleSet>")
    assert first["title"] == "Example title"
    assert first["passages"] == [{"label": "METHODS", "text": "Test methods here."}]
    assert first["url"] == "https://pubmed.ncbi.nlm.nih.gov/12345/"


def test_no_abstract_requires_abstention():
    record = {"id": "1", "title": "No abstract", "url": "", "types": [], "passages": []}
    row = Decision(record_id="1", decision="include", reason="example", passage_indices=[])
    with pytest.raises(ValueError):
        validate_decisions([record], [row])
    assert validate_decisions([record], [row.model_copy(update={"decision": "uncertain"})])[0]["evidence"] == []


def test_browser_workflow(tmp_path):
    client = create_app(tmp_path / "web.sqlite3").test_client()
    assert client.get("/").status_code == 200
    assert client.post("/runs", data={"mode": "demo"}).status_code == 400
    with client.session_transaction() as browser:
        token = browser["token"]
    created = client.post("/runs", data={"mode": "demo", "token": token})
    detail = created.headers["Location"]
    assert "医学文献证据工作台" in client.get(detail).get_data(as_text=True)
    assert client.get(detail + "/evidence.csv").status_code == 409
    result = client.post(detail + "/execute", data={"token": token, "interrupt": "yes"}, follow_redirects=True)
    assert "继续初筛" in result.get_data(as_text=True)
    result = client.post(detail + "/execute", data={"token": token}, follow_redirects=True)
    assert "查看来源片段" in result.get_data(as_text=True)
    final = client.post(detail + "/review", data={
        "token": token, "decision-DEMO-01": "include",
        "decision-DEMO-02": "exclude", "decision-DEMO-03": "uncertain",
    }, follow_redirects=True)
    assert "导出 CSV" in final.get_data(as_text=True)
    assert "DEMO-03" in client.get(detail + "/evidence.csv").get_data(as_text=True)


class ScriptedModel(DemoChatModel):
    replies: list[AIMessage]
    observed: list[ToolMessage] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.observed.extend(message for message in messages if isinstance(message, ToolMessage))
        reply = self.replies.pop(0) if self.replies else AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=reply)])


def tool_call(name, call_id, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "id": call_id, "args": args}])


def test_runtime_rejects_builtin_tool_even_if_model_emits_its_name():
    model = ScriptedModel(replies=[tool_call("ls", "blocked")])
    with pytest.raises(RuntimeError, match="未提交"):
        screen(retrieve("demo", "")[:1], DEMO_SCOPE, model)
    assert any(message.tool_call_id == "blocked" and message.status == "error"
               and "允许列表" in message.content for message in model.observed)


def test_screening_rejects_early_and_malformed_submission_and_keeps_first_valid_result():
    row = {"record_id": "DEMO-01", "decision": "include", "reason": "first", "passage_indices": [0]}
    model = ScriptedModel(replies=[
        tool_call("submit_decisions", "early", rows=[row]),
        tool_call("read_records", "read"),
        tool_call("submit_decisions", "bad", rows=[{**row, "passage_indices": [True]}]),
        tool_call("submit_decisions", "valid", rows=[row]),
        tool_call("submit_decisions", "duplicate", rows=[{**row, "reason": "overwrite"}]),
    ])
    result, = screen(retrieve("demo", "")[:1], DEMO_SCOPE, model)
    assert result["reason"] == "first"
    observed = {message.tool_call_id: message for message in model.observed}
    assert "先读取" in observed["early"].content
    assert observed["bad"].status == "error"
    assert "已提交" in observed["duplicate"].content


def test_recursion_limit_stops_repeated_read_calls():
    model = ScriptedModel(replies=[tool_call("read_records", f"read-{index}") for index in range(30)])
    with pytest.raises(GraphRecursionError):
        screen(retrieve("demo", "")[:1], DEMO_SCOPE, model)
    assert model.replies


@pytest.mark.parametrize("invalid", [
    {"passage_indices": ["0"]}, {"passage_indices": [False]}, {"passage_indices": [0.0]},
    {"unknown_field": True}, {"decision": "accept"},
])
def test_decision_schema_rejects_coercion_and_unknown_fields(invalid):
    row = {"record_id": "1", "decision": "include", "reason": "test", "passage_indices": [0]}
    with pytest.raises(ValidationError):
        Decision.model_validate({**row, **invalid})


def test_duplicate_source_and_duplicate_submissions_are_rejected():
    record = retrieve("demo", "")[0]
    row = Decision(record_id=record["id"], decision="include", reason="test", passage_indices=[0])
    with pytest.raises(ValueError, match="编号重复"):
        validate_decisions([record, record], [row])
    with pytest.raises(ValueError, match="恰好"):
        validate_decisions([record], [row, row])


@pytest.mark.parametrize("failure", [429, 503, TimeoutError])
def test_pubmed_transient_failure_retries_once(monkeypatch, failure):
    requests = []
    pauses = []

    def open_url(url, timeout):
        requests.append(url)
        if len(requests) == 1:
            if failure is TimeoutError:
                raise TimeoutError
            raise HTTPError(url, failure, "test", Message(), io.BytesIO())
        return io.BytesIO(b"ok")

    monkeypatch.setattr(sources, "urlopen", open_url)
    monkeypatch.setattr(sources.time, "sleep", pauses.append)
    assert sources._request("esearch.fcgi") == b"ok"
    assert len(requests) == 2 and pauses == [1]


@pytest.mark.parametrize(("status", "retry_after", "attempts"), [
    (400, "", 1), (429, "10", 1), (429, "Wed, 21 Oct 2099 07:28:00 GMT", 1), (503, "", 2),
])
def test_pubmed_permanent_or_long_wait_stops(monkeypatch, status, retry_after, attempts):
    requests = []

    def open_url(url, timeout):
        requests.append(url)
        headers = Message()
        headers["Retry-After"] = retry_after
        raise HTTPError(url, status, "test", headers, io.BytesIO())

    monkeypatch.setattr(sources, "urlopen", open_url)
    monkeypatch.setattr(sources.time, "sleep", lambda delay: None)
    with pytest.raises(sources.PubMedError, match=f"HTTP {status}"):
        sources._request("esearch.fcgi")
    assert len(requests) == attempts


def test_retrieval_deduplicates_orders_and_accepts_records_without_abstract(monkeypatch):
    requests = []
    xml = b"""<PubmedArticleSet>
      <PubmedArticle><MedlineCitation><PMID>10</PMID><Article>
        <ArticleTitle>Journal paper</ArticleTitle>
        <PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList>
      </Article></MedlineCitation></PubmedArticle>
      <PubmedBookArticle><BookDocument><PMID>20</PMID><ArticleTitle>Book chapter</ArticleTitle>
        <PublicationType>Review</PublicationType></BookDocument></PubmedBookArticle>
    </PubmedArticleSet>"""

    def request(endpoint, **params):
        requests.append(params)
        return b'{"esearchresult":{"idlist":["20","20","10"]}}' if endpoint == "esearch.fcgi" else xml

    monkeypatch.setattr(sources, "_request", request)
    monkeypatch.setattr(sources.time, "sleep", lambda delay: None)
    records = retrieve("live", "test", limit=3)
    assert [record["id"] for record in records] == ["20", "10"]
    assert records[1]["passages"] == [] and records[1]["types"] == ["Journal Article"]
    assert requests[0]["retmax"] == 3 and requests[1]["id"] == "20,10"


@pytest.mark.parametrize("search_result", [b"not JSON", b'{"esearchresult":{"idlist":[123]}}'])
def test_malformed_pubmed_payload_does_not_start_fetch(monkeypatch, search_result):
    def request(endpoint, **params):
        assert endpoint == "esearch.fcgi"
        return search_result

    monkeypatch.setattr(sources, "_request", request)
    with pytest.raises(sources.PubMedError):
        retrieve("live", "test")


def test_retrieval_failure_retains_draft_and_screening_failure_retains_checkpoint(tmp_path, monkeypatch):
    flow = Workflow(tmp_path / "stages.sqlite3")
    run_id = flow.create("demo")

    def fail_retrieval(*args):
        raise sources.PubMedError("模拟网络错误")

    def fail_screening(*args):
        raise RuntimeError("simulated")

    with monkeypatch.context() as mocks:
        mocks.setattr("evidence.workflow.retrieve", fail_retrieval)
        with pytest.raises(WorkflowError, match="模拟网络错误"):
            flow.execute(run_id)
    assert flow.get(run_id)["stage"] == "draft"
    with monkeypatch.context() as mocks:
        mocks.setattr("evidence.workflow.screen", fail_screening)
        with pytest.raises(WorkflowError, match="保留检索结果"):
            flow.execute(run_id)
    assert flow.get(run_id)["stage"] == "retrieved"
    assert flow.execute(run_id)["stage"] == "review"


def test_state_change_and_event_roll_back_together(tmp_path, monkeypatch):
    flow = Workflow(tmp_path / "atomic.sqlite3")
    run_id = flow.create("demo")

    def fail_event(*args):
        raise sqlite3.OperationalError("simulated event failure")

    monkeypatch.setattr(flow, "_event", fail_event)
    with pytest.raises(sqlite3.OperationalError):
        flow.execute(run_id)
    run = flow.get(run_id)
    assert run["stage"] == "draft" and not run["records"] and len(run["events"]) == 1


def test_repeat_review_cannot_overwrite_final_choices(tmp_path):
    flow = Workflow(tmp_path / "repeat.sqlite3")
    run_id = flow.create("demo")
    run = flow.execute(run_id)
    choices = {row["id"]: row["decision"] for row in run["rows"]}
    complete = flow.review(run_id, choices)
    with pytest.raises(WorkflowError):
        flow.review(run_id, {**choices, "DEMO-01": "exclude"})
    assert flow.get(run_id) == complete


def test_http_checks_unicode_csrf_host_payload_and_live_configuration(tmp_path, monkeypatch):
    monkeypatch.delenv("EVIDENCE_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = create_app(tmp_path / "local.sqlite3").test_client()
    assert client.get("/", headers={"Host": "untrusted.example"}).status_code == 400
    assert client.get("/").status_code == 200
    assert client.post("/runs", data={"token": "中文"}).status_code == 400
    assert client.post("/runs", data={"token": "x" * 33_000}).status_code == 413
    with client.session_transaction() as browser:
        token = browser["token"]
    form = {"token": token, "mode": "live", "query": "exercise[Title]", "scope": "成人"}
    response = client.post("/runs", data=form, follow_redirects=True)
    assert "需要配置模型" in response.get_data(as_text=True)
    monkeypatch.setenv("EVIDENCE_MODEL", "placeholder-model")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-placeholder")
    response = client.post("/runs", data={**form, "query": "x" * 1001}, follow_redirects=True)
    assert "1000 字" in response.get_data(as_text=True)
    response = client.post("/runs", data=form, follow_redirects=True)
    assert "PubMed · 实时检索" in response.get_data(as_text=True)
    assert "exercise[Title]" in response.get_data(as_text=True)


def test_http_database_failure_is_retryable_without_exposing_details(tmp_path, monkeypatch):
    client = create_app(tmp_path / "database-error.sqlite3").test_client()

    def unavailable(*args):
        raise sqlite3.OperationalError("local details")

    monkeypatch.setattr(Workflow, "recent", unavailable)
    response = client.get("/")
    assert response.status_code == 503
    assert "暂时不可用" in response.get_data(as_text=True)
    assert "local details" not in response.get_data(as_text=True)

def test_live_model_initialization_error_does_not_discard_retrieval(tmp_path, monkeypatch):
    import langchain_openai

    flow = Workflow(tmp_path / "live.sqlite3")
    run_id = flow.create("live", "exercise[Title]", "成人")
    monkeypatch.setenv("EVIDENCE_MODEL", "test-model")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-placeholder")
    monkeypatch.setattr("evidence.workflow.retrieve", lambda *args: retrieve("demo", ""))

    def fail_model(**kwargs):
        assert kwargs == {"model": "test-model", "timeout": 30, "max_retries": 0}
        raise ValueError("sensitive provider details")

    monkeypatch.setattr(langchain_openai, "ChatOpenAI", fail_model)
    with pytest.raises(WorkflowError, match="保留检索结果") as error:
        flow.execute(run_id)
    assert "sensitive" not in str(error.value)
    assert flow.get(run_id)["stage"] == "retrieved"


def test_live_execution_path_with_local_model_substitute(tmp_path, monkeypatch):
    import langchain_openai

    flow = Workflow(tmp_path / "live-path.sqlite3")
    run_id = flow.create("live", "exercise[Title]", "成人")
    monkeypatch.setenv("EVIDENCE_MODEL", " test-model ")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-placeholder")
    records = retrieve("demo", "")

    def local_retrieval(mode, query):
        assert (mode, query) == ("live", "exercise[Title]")
        return records

    def local_model(**kwargs):
        assert kwargs == {"model": "test-model", "timeout": 30, "max_retries": 0}
        return DemoChatModel()

    monkeypatch.setattr("evidence.workflow.retrieve", local_retrieval)
    monkeypatch.setattr(langchain_openai, "ChatOpenAI", local_model)
    run = flow.execute(run_id)
    assert run["stage"] == "review" and run["mode"] == "live"
    assert [row["decision"] for row in run["rows"]] == ["include", "exclude", "uncertain"]


@pytest.mark.parametrize("fetch_result", [b"broken XML", b"<PubmedArticleSet/>"])
def test_malformed_or_incomplete_abstract_response_is_rejected(monkeypatch, fetch_result):
    def request(endpoint, **params):
        return b'{"esearchresult":{"idlist":["10"]}}' if endpoint == "esearch.fcgi" else fetch_result

    monkeypatch.setattr(sources, "_request", request)
    monkeypatch.setattr(sources.time, "sleep", lambda delay: None)
    with pytest.raises(sources.PubMedError):
        retrieve("live", "test")


def test_csv_preserves_pmid_and_chinese_and_escapes_formula_starts():
    data = {"stage": "complete", "mode": "live", "rows": [{
        "id": "12345", "title": "\ufeff ＝1+1", "decision": "include", "reviewed_decision": "exclude",
        "reason": "  =1+1", "evidence": [{"label": "方法", "text": "原文"}],
        "url": "https://pubmed.ncbi.nlm.nih.gov/12345/",
    }]}
    payload = export_csv(data)
    assert payload.startswith(b"\xef\xbb\xbf")
    row, = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")))
    assert row["编号"] == "12345" and row["来源片段"] == "方法 · 原文"
    assert (row["初筛"], row["复核"]) == ("纳入", "排除")
    assert row["标题"].startswith("'") and row["初筛理由"].startswith("'")
