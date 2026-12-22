import pytest

from evidence import telemetry as otel
from evidence.semantic_review import Assessment, MAX_OUTPUT_TOKENS, Relation, assess, route


RECORD = {"passages": [{"text": "Participants were assigned based on their preference."}]}
CHECK = {"id": "I1", "kind": "include", "criterion": "The participants were randomized.",
         "answer": "yes", "passage": 0, "quote": RECORD["passages"][0]["text"]}


class Reviewer:
    def __init__(self):
        self.calls = []

    def ask(self, output, prompt, data, max_tokens):
        self.calls.append((output, data, max_tokens))
        return Relation(relation="refutes")


def test_anchored_quote_can_refute_the_judgment():
    model = Reviewer()
    result = assess(RECORD, CHECK, model)
    assert result == Assessment("refutes", "local_review", True)
    assert result.escalate
    assert model.calls == [(Relation, {"criterion": CHECK["criterion"], "previous_answer": "yes",
                                       "abstract": [CHECK["quote"]], "cited_quote": CHECK["quote"]}, MAX_OUTPUT_TOKENS)]


@pytest.mark.parametrize("check", [{**CHECK, "passage": -1}, {**CHECK, "quote": "Invented"},
                                   {**CHECK, "answer": "unknown"}, {**CHECK, "criterion": "x" * 251}])
def test_invalid_or_over_budget_inputs_do_not_call_the_model(check):
    model = Reviewer()
    assert assess(RECORD, check, model).relation == "insufficient"
    assert not model.calls


def test_routing_preserves_risky_paper_and_original_judgment():
    primary = {"decision": "include", "checks": [CHECK]}
    second = {"decision": "exclude", "checks": [{**CHECK, "answer": "no"}]}
    report = route(primary, ["I1"], second=second, semantic=Assessment("refutes", "test"))
    assert report["rechecked"] and report["decision"] == "uncertain" and report["recommendation"] == "exclude"
    assert primary["decision"] == "include" and second["decision"] == "exclude"
    blocked = route(primary, ["I1"], second=second, all_recheck=True, allow_recheck=False)
    assert blocked["decision"] == "uncertain" and not blocked["rechecked"]


def test_high_risk_secondary_include_still_requires_human():
    one = {"decision": "include", "checks": [CHECK]}
    malformed = {"decision": "include", "checks": []}
    assert route(one, ["I1"], second=malformed, all_recheck=True)["decision"] == "uncertain"
    assert route(one, ["I1"])["decision"] == "include"


def test_buffered_official_sdk_flushes_finished_span(tmp_path, monkeypatch):
    monkeypatch.setenv("EVIDENCE_OTEL_DB", str(tmp_path / "test.telemetry.sqlite3"))
    monkeypatch.setenv("EVIDENCE_OTEL_BATCH", "1")
    with otel.span("batch-test") as active:
        assert active is not None
    assert otel.flush()
    assert [row["name"] for row in otel.query()] == ["batch-test"]
