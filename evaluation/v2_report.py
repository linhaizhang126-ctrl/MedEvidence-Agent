"""Generate research metrics from attempted trials; keep errors, abstentions and strata visible."""
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from .v2_transport import connect, DB, MODEL

ROOT=DB.parents[2]


def ratio(a,b):
    return a/b if b else None


def metrics(rows):
    matrix={k:dict.fromkeys(("include","exclude","uncertain","failed"),0) for k in ("include","exclude")}
    for row in rows:matrix[row["label"]][row["prediction"] or "failed"]+=1
    pos,neg=matrix["include"],matrix["exclude"]
    tp,tn=pos["include"],neg["exclude"]
    n=len(rows)
    gold=sum(pos.values());pred=tp+neg["include"]
    covered=pred+tn+pos["exclude"]
    times=sorted(r["seconds"] for r in rows if r["seconds"] is not None)
    return dict(n=n,confusion=matrix,accuracy=ratio(tp+tn,n),precision=ratio(tp,pred),recall=ratio(tp,gold),
        f1=ratio(2*tp,pred+gold),coverage=ratio(covered,n),covered_accuracy=ratio(tp+tn,covered),
        covered_precision=ratio(tp,pred),covered_recall=ratio(tp,tp+pos["exclude"]),
        covered_f1=ratio(2*tp,pred+tp+pos["exclude"]),
        abstention=ratio(pos["uncertain"]+neg["uncertain"],n),explicit_false_exclusions=pos["exclude"],
        mean_seconds=statistics.mean(times) if times else None,p95_seconds=times[math.ceil(.95*len(times))-1] if times else None)


def summarize():
    split={s["id"]:s for s in json.loads((ROOT/"v2-split.json").read_text())}
    with connect() as db:
        trials=[dict(r) for r in db.execute("select * from trials")]
        requests=[dict(r) for r in db.execute("select id,run,model,status,seconds,input,output,reserve,estimate,error from requests")]
    groups=defaultdict(list); errors=[]; calls=defaultdict(list)
    records={r["id"]:r["record"] for r in json.loads(DB.with_name("records.json").read_text(encoding="utf8"))}
    for q in requests:calls[q["run"]].append(q)
    for t in trials:
        row=dict(split[t["sample"]],**{k:t[k] for k in ("prediction","seconds","mode","phase","error","run")})
        result=json.loads(t["result"]) if t["result"] else {}
        saved=records[t["sample"]]["passages"]
        evidence=result.get("evidence",[])
        row["references"]=len(evidence)
        row["located"]=sum(passage in saved for passage in evidence)
        groups[t["phase"],t["mode"]].append(row)
        if t["error"] or t["prediction"]!=row["label"]:errors.append(row)
    reports=[]
    for (phase,mode),rows in sorted(groups.items()):
        m=metrics(rows)
        req=[q for r in rows for q in calls[r["run"]]]
        fees=sum(q["estimate"] or 0 for q in req)/1e9
        clusters=defaultdict(list)
        for row in rows:clusters[row["review"]].append(row)
        ci=[]
        if len(clusters)>1:
            rng=random.Random(4321)
            for _ in range(500):
                group=[r for k in rng.choices(list(clusters),k=len(clusters)) for r in clusters[k]]
                v=metrics(group)["recall"]
                if v is not None:ci.append(v)
        ci.sort()
        reports.append(dict(phase=phase,mode=mode,**m,recall_cluster_ci=[ci[int(.025*len(ci))],ci[min(len(ci)-1,int(.975*len(ci)))]] if ci else None,
            natural_draw=metrics([r for r in rows if r["stratum"]=="natural_draw"]),
            located=sum(r["located"] for r in rows),references=sum(r["references"] for r in rows),
            requests=len(req),input=sum(q["input"] or 0 for q in req),output=sum(q["output"] or 0 for q in req),
            known_estimate=fees,unknown_requests=sum(q["estimate"] is None for q in req),
            known_cost_per_attempt=fees/len(rows)))
    same={}
    for mode in "ABC":
        paired=defaultdict(dict)
        for t in trials:
            if split[t["sample"]]["repeat"] and t["mode"]==mode and t["phase"] in ("test","repeat1","repeat2"):
                paired[t["sample"]][t["phase"]]=t["prediction"]
        eligible=[list(r.values()) for r in paired.values() if len(r)==3]
        same[mode]={"n":len(eligible),"all_three_agree":ratio(sum(None not in a and len(set(a))==1 for a in eligible),len(eligible))}
    return dict(model=MODEL,attempted_documents=len({t["sample"] for t in trials}),attempts=len(trials),
        completed_outputs=sum(bool(t["prediction"]) for t in trials),groups=reports,stability=same,
        requests=len(requests),input=sum(q["input"] or 0 for q in requests),output=sum(q["output"] or 0 for q in requests),
        http_status=dict(Counter(str(q["status"]) for q in requests)),
        unknown_requests=sum(q["estimate"] is None for q in requests),known_estimate=sum(q["estimate"] or 0 for q in requests)/1e9,
        unknown_reserve=sum(q["reserve"] for q in requests if q["estimate"] is None)/1e9,
        gross_reserve=sum(q["reserve"] for q in requests)/1e9,bill_verified=None),errors


if __name__=="__main__":
    result,errors=summarize()
    (ROOT/"v2-results.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    (ROOT/"v2-errors.json").write_text(json.dumps(errors,indent=2),encoding="utf8")
    print(result["attempts"],result["requests"],result["known_estimate"],result["unknown_reserve"])

