"""Run the fixed V3 development and evaluation panels against one cumulative ledger."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import httpx
from langchain_openai import ChatOpenAI
from langsmith import tracing_context
from evidence.v3_screen import RULE, controlled, deep
from evidence.qwen import BASE_URL, configured_key
from evaluation.v2_run import infer, RULE as ORIGINAL, PROTOCOLS
from evaluation.v2_transport import connect, DB, MODEL, LedgerTransport, initialize
from evaluation.v3_audit import OUT
from evaluation.v3_data import CACHE

ROOT=OUT.parents[1]


def init():
    initialize()
    with connect() as c:
        c.execute("""create table if not exists v3_trials(run text primary key,id text,mode text,phase text,
                  status text,result text,error text,events text,seconds real,review integer default 0)""")
        c.execute("""create table if not exists v3_review(run text primary key, reason text not null)""")


def attempt(row,mode,phase,key):
    run="/".join(("v3",phase,mode,row["id"]))
    with connect() as c:
        if not c.execute("insert or ignore into v3_trials(run,id,mode,phase,status) values(?,?,?,?,?)",(run,row["id"],mode,phase,"running")).rowcount:return
    result=None
    events=[]
    error=None
    start=time.monotonic()
    try:
        with httpx.Client(transport=LedgerTransport(run),timeout=40,trust_env=False) as client,tracing_context(enabled=False):
            model=ChatOpenAI(model=MODEL,base_url=BASE_URL,api_key=key,http_client=client,max_retries=0,timeout=40,temperature=0,streaming=False,stream_usage=False,use_responses_api=False,extra_body={"enable_thinking":False,"max_tokens":512})
            scope=ORIGINAL+PROTOCOLS["triage"]+"\n"+row["scope"]
            if mode in ("A","B"): result=infer(mode,row["record"],scope,model)
            elif mode in ("C2","context_minimal"): result=deep(model,row["record"],scope,events,with_deep_context=mode=="C2")
            else:result=controlled(model,row["record"],scope,events,strategy=mode)
    except Exception as exc:
        error=type(exc).__name__
    review=error is not None or result["decision"]=="uncertain"
    with connect() as c:
        if review:c.execute("insert into v3_review values(?,?)",(run,error or "uncertain"))
        c.execute("update v3_trials set status='finished',result=?,error=?,events=?,seconds=?,review=? where run=?",
            (json.dumps(result,ensure_ascii=False) if result else None,error,json.dumps(events,ensure_ascii=False),time.monotonic()-start,int(review),run))


def fingerprint():
    paths=["evaluation/v3_run.py","evaluation/v3_data.py","evaluation/v2_run.py","evaluation/v2_transport.py",
           "evaluation/v3_audit.py","evaluation/v3_metrics.py","evidence/screening.py","evidence/v3_screen.py","evaluation/v3/split.json","evaluation/private/v3/records.json","requirements.txt"]
    return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}


def main():
    import msvcrt
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["dev","test","repeat"])
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    init()
    lock=DB.with_name("v3-run.lock").open("a+b")
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    with connect() as c:
        for row in c.execute("select run from v3_trials where status='running'").fetchall():
            run=row[0]
            if c.execute("select 1 from requests where run=?",(run,)).fetchone():
                c.execute("insert or ignore into v3_review values(?,?)",(run,"interrupted"))
                c.execute("update v3_trials set status='finished',error='interrupted',review=1 where run=?",(run,))
            else:c.execute("delete from v3_trials where run=?",(run,))
    dev=args.phase=="dev"
    rows=json.loads((DB.with_name("records.json") if dev else CACHE/"records.json").read_text(encoding="utf8"))
    if dev:
        rows=[r for r in rows if r["split"]=="dev"][:25]
        modes=["C2","none","risk","all"]
    else:
        with connect() as c:
            trials=c.execute("select * from v3_trials where phase='dev_fixed'").fetchall()
        labels={r["id"]:r["label"] for r in json.loads(DB.with_name("records.json").read_text(encoding="utf8"))}
        def rank(mode):
            group=[r for r in trials if r["mode"]==mode]
            if len(group)!=25:raise ValueError("incomplete development")
            tp=sum(labels[r["id"]]=="include" and r["result"] and json.loads(r["result"])["decision"]=="include" or 0 for r in group)
            correct=sum(bool(r["result"]) and json.loads(r["result"])["decision"]==labels[r["id"]] for r in group)
            return tp,correct,-sum(r["review"] for r in group),-sum(r["seconds"] or 0 for r in group)
        winner=max(["none","risk","all"],key=rank)
        manifest=dict(files=fingerprint(),model=MODEL,D=winner,metrics="all attempts; include recall, F1, retained positive via review queue, review workload, paired per-topic bootstrap",temperature=0,output=512)
        freeze=OUT/"freeze.json"
        if freeze.exists():
            if manifest!=json.loads(freeze.read_text(encoding="utf8")):raise ValueError("Frozen manifest changed")
        else:freeze.write_text(json.dumps(manifest,indent=2),encoding="utf8")
        modes=["A","B","C2",winner]
        if args.phase=="repeat":rows=rows[::10]
    jobs=[(r,m) for r in rows for m in modes]
    key=configured_key()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0,len(jobs),args.workers):
            with connect() as c:
                total,increment=c.execute("select sum(coalesce(estimate,reserve)),sum(case when run like 'v3/%' then coalesce(estimate,reserve) else 0 end) from requests").fetchone()
                if total>=29_980_000_000 or increment>=19_980_000_000:raise RuntimeError("Insufficient budget headroom")
                recent=c.execute("select status from requests where run like 'v3/%' order by id desc limit 5").fetchall()
                if recent and any(r[0] in (401,402,403) for r in recent):raise RuntimeError("provider authorization failed")
                if len(recent)==5 and all(r[0]!=200 for r in recent):raise RuntimeError("consecutive provider failures")
                if any(r[0]==429 for r in recent):time.sleep(5)
            list(pool.map(lambda j:attempt(*j,"dev_fixed" if dev else args.phase,key),jobs[start:start+args.workers]))
    print(args.phase,"finished",flush=True)


if __name__=="__main__":main()

