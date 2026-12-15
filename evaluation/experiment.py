"""Fixed-abstract, paired A/B/C experiment; fresh network access only with explicit flags."""
import argparse
from time import perf_counter
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from evidence.qwen import Qwen, configured_key, create_budget
from evidence.sources import retrieve
from .compare import run_mode
from .metrics import score

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--approved",action="store_true")
    parser.add_argument("--limit",type=int,default=1,choices=range(1,41))
    args=parser.parse_args()
    from .labels import samples_with_labels
    samples=samples_with_labels()
    local=ROOT/"private";local.mkdir(exist_ok=True)
    snapshot=local/"abstracts.json"
    if args.freeze:
        if snapshot.exists():
            raise SystemExit("Frozen corpus already exists.")
        records={}
        for start in range(0,len(samples),20):
            batch=samples[start:start+20]
            query=" OR ".join(s["pmid"]+"[PMID]" for s in batch)
            records.update({r["id"]:r for r in retrieve("live",query,limit=len(batch))})
        for s in samples:
            passages=records[s["pmid"]]["passages"]
            if hashlib.sha256(json.dumps(passages,ensure_ascii=False).encode()).hexdigest()!=s["source_hash"]:
                raise SystemExit("Source drift: "+s["pmid"])
        snapshot.write_text(json.dumps(records,ensure_ascii=False),encoding="utf8")
    print("A/B/C use identical fixed records, qwen-plus, max 40 requests / 500000 input / 30000 output / CNY 2")
    if not args.approved:
        return
    records=json.loads(snapshot.read_text(encoding="utf8"))
    folder=local/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir()
    budget=create_budget()
    def emit(event,**fields):
        with (folder/"trace.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(dict(event=event,**fields),default=lambda x:getattr(x,"__name__",None))+"\n")
    provider=Qwen(configured_key(),budget,emit)
    try:
        for sample in samples[:args.limit]:
            for mode in "ABC":
                started=perf_counter()
                before=budget.requests
                outcome = dict(sample, mode=mode, decision=None)
                try:
                    result, = run_mode(mode, records[sample["pmid"]], sample["scope"]+" "+sample["question"], provider.chat())
                    outcome.update(decision=result["decision"], indices=result["passage_indices"], status="completed")
                except Exception as error:
                    outcome.update(status="failed", error_type=type(error).__name__)
                    raise
                finally:
                    outcome.update(requests=budget.requests-before, seconds=perf_counter()-started)
                    with (folder/"results.jsonl").open("a",encoding="utf8") as f:
                        print(json.dumps(outcome, ensure_ascii=False), file=f)
    finally:
        provider.client.close()
        (folder/"cost.json").write_text(json.dumps(budget.report()),encoding="utf8")
        path=folder/"results.jsonl"
        rows=[json.loads(line) for line in path.read_text(encoding="utf8").splitlines()] if path.exists() else []
        (folder/"metrics.json").write_text(json.dumps({m:score([r for r in rows if r["mode"]==m]) for m in "ABC"}),encoding="utf8")


if __name__=="__main__":
    main()
