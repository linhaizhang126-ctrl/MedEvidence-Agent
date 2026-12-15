"""Paired controlled faults using the production decision pipeline with recorded Qwen responses."""
import copy
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from langchain_openai.chat_models.base import _convert_dict_to_message

from evidence import v3_screen
from evidence.screening import Decision, validate_decisions, DemoChatModel
from evidence.sources import retrieve
from evidence.workflow import Workflow, WorkflowError
from evaluation.v2_transport import connect,DB
from evaluation.v3_audit import OUT


class Replay:
    def __init__(self, choices):
        self.choices=iter(choices)
    def bind_tools(self,*args,**kwargs):
        return self
    def invoke(self,*args,**kwargs):
        return _convert_dict_to_message(next(self.choices)["message"])


def checkpoint(enabled):
    from evidence import screening
    records=retrieve("demo","")
    calls=[]
    def screen(records,scope,model,trace):
        calls.append(records[0]["id"])
        if len(calls)==2:raise TimeoutError("controlled")
        return screening.screen(records,scope,model,trace)
    provider=SimpleNamespace(model="demo",chat=DemoChatModel,task_trace=lambda *a:nullcontext())
    with TemporaryDirectory() as tmp, patch("evidence.workflow.screen",screen):
        flow=Workflow(Path(tmp)/"demo.sqlite")
        task=flow.create("live","demo","demo",independent=True)
        try:flow.execute(task,provider=provider,snapshot=records)
        except WorkflowError:pass
        flow=Workflow(Path(tmp)/"demo.sqlite")
        if not enabled:
            with flow.connection() as db:
                db.execute("update runs set payload=json_set(payload,'$.rows',json('[]')) where id=?",(task,))
        result=flow.execute(task,provider=provider,snapshot=records)
        return dict(module="checkpoint",enabled=enabled,rows=len(result["rows"]),stage=result["stage"],
            first_item_calls=calls.count(records[0]["id"]),cost=0,source="controlled production workflow")


def main():
    dev={r["id"]:r for r in json.loads(DB.with_name("records.json").read_text(encoding="utf8"))}
    out=[]
    with connect() as db:
        jobs=db.execute("select run,id from v3_trials where phase='dev_fixed' and mode='none' and error is null order by id limit 20").fetchall()
        for job in jobs:
            choices=[json.loads(q[0])[0] for q in db.execute("select response from requests where run=? and status=200 order by id",(job["run"],))]
            record=dev[job["id"]]["record"]
            for module in ("json_repair","schema","bounds"):
                for enabled in (True,False):
                    ch=copy.deepcopy(choices)
                    func=ch[-1]["message"]["tool_calls"][0]["function"]
                    obj,_=v3_screen.arguments(func["arguments"])
                    context=nullcontext()
                    if module=="json_repair":
                        func["arguments"]=json.dumps(obj)[:-1]
                    if module=="schema":
                        obj["unrecognized"]="injected"
                        func["arguments"]=json.dumps(obj)
                        if not enabled:
                            context=patch.object(v3_screen,"accepted",lambda rec,v:validate_decisions([rec],[Decision.model_construct(**v)])[0])
                    if module=="bounds":
                        idx=len(record["passages"])
                        obj["passage_indices"]=[idx]
                        func["arguments"]=json.dumps(obj)
                        if not enabled:
                            def unchecked(rec,v):
                                # Allow one out-of-bounds citation through; keep all other checks.
                                padded={**rec,"passages":rec["passages"]+[None]}
                                return validate_decisions([padded],[Decision.model_validate(v)])[0]
                            context=patch.object(v3_screen,"accepted",unchecked)
                    try:
                        with context:
                            result=v3_screen.controlled(Replay(ch),record,dev[job["id"]]["scope"],[],repair=enabled if module=="json_repair" else True)
                        outcome="accepted"
                    except (TypeError,ValueError,KeyError,IndexError) as error:
                        outcome=type(error).__name__
                    out.append(dict(id=job["id"],module=module,enabled=enabled,outcome=outcome,cost=0,source="controlled replay of real development responses"))
    out.extend(checkpoint(e) for e in (True,False))
    (OUT/"ablations.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(Counter((o["module"],o["enabled"],o.get("outcome",o.get("stage"))) for o in out))


if __name__=="__main__":main()

