"""Paired offline checks and an isolated prompt ablation on fixed development IDs."""
import argparse
import json
from pathlib import Path
from copy import deepcopy
from evidence.screening import Decision, validate_decisions
from .v2_transport import DB, connect
from .v2_run import trial, PROTOCOLS, configured_key


def replay():
    records={r["id"]:r for r in json.loads(DB.with_name("records.json").read_text(encoding="utf8")) if r["split"]=="dev"}
    examples=list(records.values())[:20]
    out=[]
    for variant in ("evidence_bounds","strict_schema","correction","checkpoint","uncertain_routing"):
        for enabled in (True,False):
            values=[]
            for sample in examples:
                record=sample["record"]
                valid=dict(record_id=record["id"],decision="include",reason="controlled fixture",passage_indices=[0])
                bad=deepcopy(valid)
                if variant=="evidence_bounds":
                    bad["passage_indices"]=[len(record["passages"])]
                    row=Decision.model_validate(bad)
                    if enabled:
                        try:validate_decisions([record],[row]);value=1
                        except ValueError:value=0
                    else:value=1
                elif variant=="strict_schema":
                    bad["unexpected"]=1
                    try:
                        if enabled:Decision.model_validate(bad)
                        else:Decision.model_validate({k:bad[k] for k in valid})
                        value=1
                    except ValueError:value=0
                elif variant=="correction":
                    bad["passage_indices"]=[-1];value=0
                    for proposal in ([bad,valid] if enabled else [bad]):
                        try:validate_decisions([record],[Decision.model_validate(proposal)]);value=1;break
                        except ValueError:pass
                elif variant=="checkpoint":
                    # Same deterministic sequence, crash after first committed item.
                    saved=set();calls=[]
                    for attempt in range(2):
                        for i in range(3):
                            if enabled and i in saved:continue
                            if attempt==0 and i==1:break
                            calls.append(i);saved.add(i)
                    value=calls.count(0)
                else:
                    # Identical abstaining output, vary only downstream routing.
                    value=int(("review" if enabled else "exclude")=="review")
                values.append(value)
            out.append(dict(module=variant,enabled=enabled,n=len(values),sum=sum(values),
                measure={"evidence_bounds":"invalid citation accepted","strict_schema":"extra field accepted",
                "correction":"fixed submission accepted","checkpoint":"executions of first item",
                "uncertain_routing":"abstention sent to reviewer"}[variant],
                source="controlled offline policy replay",paid_requests=0))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--few-shot",action="store_true")
    args=parser.parse_args()
    out=replay()
    if args.few_shot:
        control=PROTOCOLS["triage"]
        phrase=" For example, a reason can be: Wrong population; this study enrolled adults only."
        assert phrase in control
        PROTOCOLS["no_example"]=control.replace(phrase,"")
        records=json.loads(DB.with_name("records.json").read_text(encoding="utf8"))
        key=configured_key()
        for row in [r for r in records if r["split"]=="dev"][:10]:
            trial(row,"C","ablate_no_example","no_example",key)
    with connect() as db:
        pairs=list(db.execute("""SELECT a.sample,a.prediction,b.prediction FROM trials a JOIN trials b
               ON a.sample=b.sample AND a.mode=b.mode WHERE a.phase='ablate_no_example' AND b.phase='dev2'"""))
    out.append(dict(module="reason_example",source="real paired development trials",pairs=[list(x) for x in pairs],
                    agreement=sum(a==b and a is not None for _,a,b in pairs),n=len(pairs)))
    Path(__file__).with_name("v2-ablations.json").write_text(json.dumps(out,indent=2),encoding="utf8")


if __name__=="__main__":main()
