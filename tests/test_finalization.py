import json
import sys
from types import SimpleNamespace
import pytest
from app import create_app
from evaluation import experiment, labels
from evaluation.metrics import cohort_metrics


def test_reference_labels_require_evidence_and_survive_reload(tmp_path,monkeypatch):
    import hashlib
    monkeypatch.setattr(labels,"ROOT",tmp_path)
    (tmp_path/"private").mkdir()
    ps=[{"label":"A","text":"text for a fixture"}]
    sample=dict(id="fixture",pmid="1",question="q",scope="scope",title="Fixture",url="",human_confirmed=False,
                source_hash=hashlib.sha256(json.dumps(ps,ensure_ascii=False).encode()).hexdigest())
    (tmp_path/"samples.json").write_text(json.dumps([sample]))
    (tmp_path/"private/abstracts.json").write_text(json.dumps({"1":{"passages":ps}}))
    (tmp_path/"fault-results.csv").write_text("controlled_fault,mode,first_record_executions\\n")
    client=create_app(tmp_path/"work.sqlite3").test_client()
    assert client.get("/evaluation/fixture").status_code==200
    with client.session_transaction() as session:
        token=session["token"]
    body={"token":token,"label":"include","reason":"tested"}
    client.post("/evaluation/fixture",data=body)
    assert not labels.samples_with_labels()[0]["human_confirmed"]
    assert client.post("/evaluation/fixture",data={**body,"indices":"0"}).status_code==303
    assert labels.samples_with_labels()[0]["reference_evidence"]==[0]
    assert json.loads((tmp_path/"samples.json").read_text())[0]["human_confirmed"] is False


@pytest.mark.parametrize("failure",[False,True])
def test_paired_trial_jsonlines_and_failure_denominator(tmp_path,monkeypatch,failure):
    monkeypatch.setattr(experiment,"ROOT",tmp_path)
    monkeypatch.setattr(labels,"samples_with_labels",lambda:[dict(pmid="1",scope="scope",question="q",
                                                              human_confirmed=True,reference_label="include")])
    (tmp_path/"private").mkdir()
    (tmp_path/"private/abstracts.json").write_text('{"1":{}}')
    monkeypatch.setattr(sys,"argv",["experiment","--approved"])
    monkeypatch.setattr(experiment,"configured_key",lambda:"fixture")
    def provider(key,budget,emit):
        emit("fixture_start");emit("fixture_end")
        return SimpleNamespace(client=SimpleNamespace(close=lambda:None),chat=lambda:None)
    monkeypatch.setattr(experiment,"Qwen",provider)
    def run(mode,*args):
        if failure and mode=="B":
            raise ValueError("fixture")
        return [dict(decision="include",passage_indices=[0])]
    monkeypatch.setattr(experiment,"run_mode",run)
    if failure:
        with pytest.raises(ValueError): experiment.main()
    else:
        experiment.main()
    folder=next(p.parent for p in tmp_path.glob("private/*/metrics.json"))
    assert len((folder/"trace.jsonl").read_text().splitlines())==2
    rows=[json.loads(line) for line in (folder/"results.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(rows)==(2 if failure else 3)
    metrics=json.loads((folder/"metrics.json").read_text())
    assert metrics["B"]["coverage"]==(0 if failure else 1)
    assert metrics["C"]["gold_n"]==(0 if failure else 1)


def test_cohort_denominators():
    result=cohort_metrics([{"stage":"complete","human_actions":2,"duration_seconds":12},{"stage":"retrieved"}],
                          [{"recovered":True}],[{"supported":None},{"supported":False}])
    assert result["completion"]["value"]==0.5 and result["recovery"]["value"]==1
    assert result["semantic_support"]=={"numerator":0,"denominator":1,"value":0}
    assert result["known_human_actions"]==2 and result["completed_mean_seconds"]==12
    assert result["verified_cost_cny"] is None
