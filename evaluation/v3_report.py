"""Offline, reproducible report builder. Outputs contain no abstracts or API credentials."""
from collections import Counter, defaultdict
import hashlib
import json
import random
import re
from pathlib import Path
from statistics import mean
from .v2_transport import connect, DB, MODEL
from .v3_audit import OUT
from .v3_data import CACHE
from .v3_metrics import summarize
from evidence.screening import Decision,validate_decisions

ROOT=OUT.parents[1]


def save(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")


def ci(values):
    ordered=sorted(v for v in values if v is not None)
    return [ordered[int((len(ordered)-1)*p)] for p in (.025,.975)] if ordered else None


def redact_arguments(raw):
    allowed={"rows","record_id","decision","reason","passage_indices","include","exclude","uncertain"}
    def replace(match):
        text=match.group(0)
        try:value=json.loads(text)
        except ValueError:return '"<unparsed>"'
        if value in allowed or (value.isascii() and value.isdigit() and len(value)<=12):return text
        return json.dumps(f"<redacted:{len(value)}>")
    scrub=re.sub(r'"(?:\\.|[^"\\])*"', replace, raw)
    # Leave structural punctuation while masking free text in an unfinished string.
    return re.sub(r'(?<=[\]\}])\s*[A-Za-z]{3,}.*$', '<redacted tail>', scrub)


def report():
    records=json.loads(DB.with_name("records.json").read_text(encoding="utf8"))+json.loads((CACHE/"records.json").read_text(encoding="utf8"))
    lookup={r["id"]:r for r in records}
    with connect() as c:
        trials=[dict(r) for r in c.execute("select * from v3_trials where status='finished' order by run")]
        calls=[dict(r) for r in c.execute("select * from requests where run like 'v3/%' order by id")]
        queue={r[0] for r in c.execute("select run from v3_review")}
        v2=c.execute("select sum(estimate),sum(case when estimate is null then reserve else 0 end) from requests where run not like 'v3/%'").fetchone()
        samples=[dict(r) for r in c.execute("select b.id,q.run,b.body from v3_bodies b join requests q on q.id=b.id order by b.id")]
    byrun=defaultdict(list)
    for q in calls:byrun[q["run"]].append(q)
    groups=defaultdict(list)
    predictions=[]
    failures=[]
    body_examples={}
    for b in samples:
        body=json.loads(b["body"])
        signature=(b["run"].split("/")[1],tuple(t["function"]["name"] for t in body.get("tools",[])),str(body.get("tool_choice")))
        if signature not in body_examples:body_examples[signature]=dict(id=b["id"],run=b["run"],body=body)
    for t in trials:
        src=lookup[t["id"]]
        result=json.loads(t["result"]) if t["result"] else {}
        req=byrun[t["run"]]
        label=src["label"]
        mode=t["mode"];phase=t["phase"]
        r=dict(id=t["id"],run=t["run"],review_topic=src["review"],stratum=src["stratum"],pmid=src["pmid"],
            label=label,prediction=result.get("decision","failed"),queued=t["run"] in queue,error=t["error"],
            seconds=t["seconds"],cost=sum(q["estimate"] or 0 for q in req)/1e9,requests=len(req),
            references=len(result.get("evidence",[])),located=sum(e in src["record"]["passages"] for e in result.get("evidence",[])),
            indices=result.get("passage_indices",[]))
        # Count project submissions in actual provider responses, before adapter recovery.
        submitted=[]
        validity=[]
        for q in req:
            for choice in json.loads(q["response"] or "[]"):
                for tc in choice["message"].get("tool_calls",[]):
                    if tc["function"]["name"]!="submit_decisions":continue
                    try:
                        obj=json.loads(tc["function"]["arguments"])
                    except json.JSONDecodeError:
                        submitted.append(False);validity.append(False)
                        continue
                    submitted.append(True)
                    try:
                        validate_decisions([src["record"]],[Decision.model_validate(obj)])
                        validity.append(True)
                    except ValueError:validity.append(False)
        r.update(first_valid=validity[0] if validity else None,submissions=len(submitted),json_valid=sum(submitted),first_parsed=submitted[0] if submitted else None)
        groups[phase,mode].append(r);predictions.append(r)
        if t["error"]:
            failures.append(dict(run=t["run"],error=t["error"],http=[dict(id=q["id"],status=q["status"],error=q["error"],
                output_tokens=q["output"],choices=[dict(finish=ch.get("finish_reason"),tools=[dict(name=tc["function"]["name"],
                redacted_arguments=redact_arguments(tc["function"]["arguments"]),arguments_sha256=hashlib.sha256(tc["function"]["arguments"].encode()).hexdigest(),
                shape=tc["function"]["arguments"][-4:] if tc["function"]["arguments"][-4:].strip() in ("}","]","}]","}]}") else None)
                for tc in ch["message"].get("tool_calls",[])]) for ch in json.loads(q["response"] or "[]")]) for q in req]))
    metrics=[]
    for (phase,mode),rows in sorted(groups.items()):
        summary=summarize(rows)
        themes={topic:summarize([r for r in rows if r["review_topic"]==topic]) for topic in sorted({r["review_topic"] for r in rows})}
        metrics.append(dict(phase=phase,mode=mode,**summary,topics=themes,natural=summarize([r for r in rows if r["stratum"] in ("natural","natural_draw")]),
            references=sum(r["references"] for r in rows),located=sum(r["located"] for r in rows),
            initial_valid=sum(r['first_valid'] is True for r in rows),initial_json_valid=sum(r["first_parsed"] is True for r in rows),submissions=sum(r["submissions"] for r in rows),
            valid_json=sum(r["json_valid"] for r in rows),validated=sum(r["prediction"]!="failed" for r in rows)))
    winner=json.loads((OUT/"freeze.json").read_text(encoding="utf8"))["D"]
    diffs=[]
    for mode in ["A","C2",winner]:
        b={r["id"]:r for r in groups["test","B"]}; matched=[(r,b[r["id"]]) for r in groups["test",mode] if r["id"] in b]
        topics=sorted({r["review_topic"] for r,_ in matched})
        if not topics:continue
        counts={t:(sum((r["prediction"]=="include")-(ref["prediction"]=="include") for r,ref in matched if r["review_topic"]==t and r["label"]=="include"),
            sum(r["label"]=="include" and r["review_topic"]==t for r,_ in matched)) for t in topics}
        rng=random.Random(790)
        def delta(selected):
            n=sum(counts[t][1] for t in selected)
            return sum(counts[t][0] for t in selected)/n if n else None
        diffs.append(dict(mode=mode,against="B",pairs=len(matched),recall_delta=delta(topics),
            cluster_ci=ci([delta(rng.choices(topics,k=len(topics))) for _ in range(1000)])))
    stability={}
    for mode in ("A","B","C2",winner):
        first={r["id"]:r["prediction"] for r in groups["test",mode]}
        reps=groups["repeat",mode]
        stability[mode]=dict(n=len(reps),same=sum(r["prediction"]!="failed" and first.get(r["id"])==r["prediction"] for r in reps))
    known=sum(q["estimate"] or 0 for q in calls)/1e9
    unknown=sum(q["reserve"] for q in calls if q["estimate"] is None)/1e9
    cost=dict(v2_known=v2[0]/1e9,v2_unknown_reserve=v2[1]/1e9,v3_known=known,v3_unknown_reserve=unknown,
        input=sum(q["input"] or 0 for q in calls),output=sum(q["output"] or 0 for q in calls),requests=len(calls),
        unknown=sum(q["estimate"] is None for q in calls),remaining=min(20-known-unknown,30-known-unknown-sum(v2)/1e9),
        cumulative_remaining=30-known-unknown-sum(v2)/1e9,bill_verified=None)
    save("predictions.json",predictions);save("failures.json",failures);save("request-examples.json",list(body_examples.values()))
    save("results.json",dict(groups=metrics,paired=diffs,stability=stability,cost=cost,D=winner))
    return metrics,cost


if __name__=="__main__":report()

