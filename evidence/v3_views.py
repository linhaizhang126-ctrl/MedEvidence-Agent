"""Local V3 experiment inspection and blinded evidence assessment."""
import json
from pathlib import Path
import sqlite3

from flask import abort, redirect, render_template, request, send_from_directory, url_for

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"evaluation/v3"
LEDGER=ROOT/"evaluation/private/v2/ledger.sqlite3"


def read(name, default):
    path=OUT/name
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else default


def register(app,flow):
    def ledger():
        if not LEDGER.is_file():abort(404)
        db=sqlite3.connect(LEDGER.as_uri()+"?mode=ro",uri=True)
        db.row_factory=sqlite3.Row
        return db

    @app.get("/evaluation/v3")
    def v3_center():
        from evaluation.release_metrics import dashboard
        summary=read("results.json",{})
        ratings=[]
        blind=read("blind-panel.json",[])
        completed=set()
        with flow.connection() as db:
            if db.execute("select 1 from sqlite_master where type='table' and name='v3_annotations'").fetchone():
                for run,support in db.execute("select run,support from v3_annotations where support is not null"):
                    completed.add(run)
                    ratings.extend(json.loads(support))
        semantics={"rated":len(ratings),"supported":ratings.count("supported")}
        return render_template("evaluation_v3.html",result=summary,semantics=semantics,blind=blind,completed=completed,release=dashboard(read),local_data=LEDGER.is_file(),
            factors=read("factor-summary.json",[]),ablations=read("ablations.json",[]),examples=read("examples.json",[]))

    @app.get("/evaluation/v3/download/<name>")
    def v3_download(name):
        if name not in {"predictions.json","split.json","results.json","factor-summary.json","ablations.json","freeze.json","failures.json"}:abort(404)
        return send_from_directory(OUT,name,as_attachment=True)

    @app.get("/evaluation/v3/trials")
    def v3_trials():
        pmid=request.args.get("pmid","").strip()
        if pmid and (not pmid.isascii() or not pmid.isdigit() or len(pmid)>12):abort(400)
        page=max(1,min(10000,request.args.get("page",1,type=int)))
        query="select t.run,t.id,t.mode,t.error,t.review from v3_trials t where t.phase='test'"
        params=[]
        if pmid:query+=" and t.id like ?";params.append("%-"+pmid)
        if request.args.get("review")=="1":query+=" and t.review=1"
        with ledger() as db:
            trials=db.execute(query+" order by t.id,t.mode limit 51 offset ?",params+[(page-1)*50]).fetchall()
        return render_template("v3_trials.html",trials=trials[:50],more=len(trials)>50,page=page,pmid=pmid,review=request.args.get("review",""))

    @app.route("/evaluation/v3/trial/<path:run>",methods=["GET","POST"])
    def v3_trial(run):
        with ledger() as db:
            trial=db.execute("select * from v3_trials where run=?",(run,)).fetchone()
            if trial is None:abort(404)
            calls=db.execute("select id,created,status,model,seconds,input,output,error from requests where run=? order by id",(run,)).fetchall()
        result=json.loads(trial["result"] or "{}")
        if not result and trial["phase"] in ("test","repeat"):
            corpus=ROOT/"evaluation/private/v3/records.json"
            if corpus.exists():
                result=next((r["record"] for r in json.loads(corpus.read_text(encoding="utf8")) if r["id"]==trial["id"]),{})
        with flow.connection() as db:
            db.execute("create table if not exists v3_review_actions(run text primary key, decision text, note text, created text default current_timestamp)")
            if request.method=="POST":
                decision=request.form.get("decision","")
                note=request.form.get("note","").strip()
                if not trial["review"] or decision not in ("include","exclude","uncertain") or not 1<=len(note)<=1000:abort(400)
                if not db.execute("insert or ignore into v3_review_actions(run,decision,note) values(?,?,?)",(run,decision,note)).rowcount:abort(409)
                return redirect(url_for("v3_trial",run=run),303)
            action=db.execute("select * from v3_review_actions where run=?",(run,)).fetchone()
        return render_template("v3_trial.html",trial=trial,calls=calls,action=action,events=json.loads(trial["events"] or "[]"),result=result)

    @app.route("/evaluation/v3/blind/<int:case>",methods=["GET","POST"])
    def v3_blind(case):
        panel=read("blind-panel.json",[])
        if not 1<=case<=len(panel):abort(404)
        item=panel[case-1]
        with ledger() as db:
            row=db.execute("select result from v3_trials where run=?",(item["run"],)).fetchone()
        if not row or not row["result"]:abort(404)
        result=json.loads(row["result"])
        corpus=json.loads((ROOT/"evaluation/private/v3/records.json").read_text(encoding="utf8"))
        src=next(r for r in corpus if r["id"]==item["id"])
        with flow.connection() as db:
            db.execute("create table if not exists v3_annotations(run text primary key,label text not null,support text,note text)")
            saved=db.execute("select * from v3_annotations where run=?",(item["run"],)).fetchone()
            if request.method=="POST":
                if saved is None:
                    value=request.form.get("label","")
                    if value not in ("include","exclude","uncertain"):abort(400)
                    db.execute("insert or ignore into v3_annotations(run,label) values(?,?)",(item["run"],value))
                else:
                    values=request.form.getlist("support")
                    if len(values)!=len(result["evidence"]) or any(v not in ("supported","unsupported","unclear") for v in values):abort(400)
                    db.execute("update v3_annotations set support=?,note=? where run=? and support is null",
                        (json.dumps(values),request.form.get("note","")[:1000],item["run"]))
                return redirect(url_for("v3_blind",case=case),303)
        return render_template("v3_blind.html",case=case,src=src,saved=saved,result=result if saved else None)

