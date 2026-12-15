"""Finish development, freeze the winning variant, then evaluate held-out and repeated panels."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from .v2_report import summarize
from .v2_transport import DB, connect


def completed(phase):
    with connect() as db:
        return db.execute("select count(*) from trials where phase=? and seconds is not null",(phase,)).fetchone()[0]


def finish(phase, expected, workers):
    for attempt in range(3):
        if completed(phase)==expected:return
        child=subprocess.run([sys.executable,"-m","evaluation.v2_run",phase,"--workers",str(workers)])
        if completed(phase)==expected:return
        with connect() as db:
            recent=db.execute("select status from requests order by id desc limit 6").fetchall()
            amount=db.execute("select sum(coalesce(estimate,reserve)) from requests").fetchone()[0]
        if amount>=29_980_000_000 or any(r[0] in (401,402,403) for r in recent):break
        time.sleep(15*(attempt+1))
        workers=max(1,workers//2)
    raise SystemExit(f"Paused at {phase}: {completed(phase)}/{expected}")


def main():
    finish("dev1",300,5)
    finish("dev2",300,8)
    path=DB.with_name("freeze.json")
    if not path.exists():
        reports=summarize()[0]["groups"]
        def rank(phase):
            group=[r for r in reports if r["phase"]==phase]
            return (sum(r["recall"] or 0 for r in group),sum(r["f1"] or 0 for r in group),-sum(r["known_estimate"] for r in group))
        winner=max(("dev1","dev2"),key=rank)
        with path.open("x") as f:
            json.dump(dict(variant={"dev1":"criteria","dev2":"triage"}[winner],
                           code=hashlib.sha256(Path(__file__).with_name("v2_run.py").read_bytes()).hexdigest(),
                           priority=["mean recall","mean f1","lower cost"],selected_on=winner),f)
    for phase,n in (("test",900),("repeat1",150),("repeat2",150)):
        finish(phase,n,8)
    subprocess.run([sys.executable,"-m","evaluation.v2_report"],check=True)


if __name__=="__main__":main()
