"""Local-only Flask interface for the evidence workflow."""

import secrets
import sqlite3
from pathlib import Path

from flask import Flask, Response, abort, flash, redirect, render_template, request, session, url_for

from evidence.screening import DECISIONS
from evidence.sources import DEMO_QUERY, DEMO_SCOPE
from evidence.trace import AgentTrace
from evidence.workflow import Workflow, WorkflowError, export_csv, live_model_ready

STAGES = {"draft": "待检索", "retrieved": "待初筛", "review": "待复核", "complete": "已确认"}


def create_app(database=None):
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=secrets.token_hex(32),
        MAX_CONTENT_LENGTH=32_768,
        SESSION_COOKIE_SAMESITE="Lax",
        TRUSTED_HOSTS=["127.0.0.1", "localhost"],
    )
    flow = Workflow(database or (Path(app.instance_path) / "runs.sqlite3"))

    # The product entry uses the budgeted Qwen provider. Explicit test databases
    # also support the historical configured-model workflow.
    from evidence.qwen import Qwen, configured_key, create_budget
    def model_ready():
        if database is not None:
            return live_model_ready()
        try:
            configured_key()
            return True
        except ValueError:
            return False

    @app.errorhandler(sqlite3.OperationalError)
    def database_unavailable(_error):
        return Response(
            "任务数据库暂时不可用。请刷新任务页面，确认当前阶段后再重试。",
            status=503, content_type="text/plain; charset=utf-8",
        )

    @app.before_request
    def check_form():
        if "token" not in session:
            session["token"] = secrets.token_urlsafe(24)
        if request.method == "POST" and not secrets.compare_digest(
            session["token"].encode("utf-8"), request.form.get("token", "").encode("utf-8"),
        ):
            abort(400)

    def find_run(run_id):
        try:
            return flow.get(run_id)
        except KeyError:
            abort(404)

    @app.get("/")
    def home():
        from evidence.v3_views import read
        from evaluation.release_metrics import dashboard
        try:
            real_example = flow.get("4b39e085dc7d406596396738bf182ed8")
        except KeyError:
            real_example = None
        return render_template(
            "index.html", recent=flow.recent(), stages=STAGES, decisions=DECISIONS,
            live_ready=model_ready(),
            demo_query=DEMO_QUERY, demo_scope=DEMO_SCOPE, release=dashboard(read), real_example=real_example,
        )

    @app.post("/runs")
    def create_run():
        try:
            mode = request.form.get("mode", "")
            if mode == "live" and not model_ready():
                raise WorkflowError("实时模式需要配置模型名称和 API 密钥。")
            limit=request.form.get("limit","6")
            if not limit.isascii() or not limit.isdigit() or len(limit)>3:
                raise WorkflowError("请输入1–100篇。")
            run_id = flow.create(
                mode, request.form.get("query", ""), request.form.get("scope", ""), limit=int(limit), question=request.form.get("question",""), independent=mode=="live",
            )
        except WorkflowError as error:
            flash(str(error))
            return redirect(url_for("home"), code=303)
        if mode == "demo" and request.form.get("fault_demo") == "yes":
            try:
                flow.execute(run_id, simulate_interrupt=True)
            except WorkflowError as error:
                flash(str(error))
        return redirect(url_for("run_detail", run_id=run_id), code=303)

    @app.get("/runs/<run_id>")
    def run_detail(run_id):
        return render_template(
            "index.html", run=find_run(run_id), recent=flow.recent(), stages=STAGES, decisions=DECISIONS,
            trace_events=AgentTrace(flow, run_id).events(),
        )

    @app.post("/runs/<run_id>/execute")
    def execute(run_id):
        find_run(run_id)
        try:
            if request.form.get("manual_pmid"):
                flow.execute(run_id,manual=True,pmid=request.form["manual_pmid"])
            elif database is None and find_run(run_id)["mode"] == "live":
                try:
                    key = configured_key()
                except ValueError as error:
                    raise WorkflowError(str(error)) from error
                if request.form.get("approve_cost") != "yes":
                    raise WorkflowError("请确认本次初筛预算。")
                from evidence.v3_product import ProductProvider
                try:
                    provider = ProductProvider(key, create_budget(), lambda *args, **fields: None)
                except ValueError as error:
                    raise WorkflowError(str(error)) from error
                try:
                    flow.execute(run_id, provider=provider, pmid=request.form.get("pmid") or None)
                finally:
                    provider.client.close()
            else:
                flow.execute(run_id, simulate_interrupt=request.form.get("interrupt") == "yes")
        except WorkflowError as error:
            flash(str(error))
        return redirect(url_for("run_detail", run_id=run_id), code=303)

    @app.post("/runs/<run_id>/review")
    def review(run_id):
        run = find_run(run_id)
        try:
            pmid=request.form.get("save_pmid")
            if pmid:
                flow.save_review(run_id,pmid,request.form.get("decision-"+pmid),request.form.get("reason-"+pmid,""),request.form.get("note-"+pmid,""),expected_version=request.form.get("review_version"))
                return redirect(url_for("run_detail",run_id=run_id),code=303)
            flow.review(run_id, {row["id"]: request.form.get(f"decision-{row['id']}") for row in run["rows"]},
                        {r["id"]:request.form.get("note-"+r["id"],"") for r in run["rows"]},
                        {r["id"]:request.form.get("reason-"+r["id"],"") for r in run["rows"]},expected_version=request.form.get("review_version"))
        except WorkflowError as error:
            flash(str(error))
        return redirect(url_for("run_detail", run_id=run_id), code=303)

    @app.get("/runs/<run_id>/evidence.csv")
    def download(run_id):
        try:
            payload = export_csv(find_run(run_id))
        except WorkflowError:
            abort(409)
        return Response(payload, content_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="evidence-{run_id[:8]}.csv"'})

    @app.post("/runs/<run_id>/pause")
    def pause(run_id):
        find_run(run_id)
        with flow.connection() as db:
            db.execute("INSERT OR IGNORE INTO validation_receipts(name) VALUES (?)", ("cancel-"+run_id,))
        return redirect(url_for("run_detail",run_id=run_id),code=303)

    @app.get("/runs/<run_id>/report.<fmt>")
    def report(run_id,fmt):
        from evidence.reporting import report_bytes
        run=find_run(run_id)
        if fmt not in {"md","json"}:
            abort(404)
        if run["stage"]!="complete":
            abort(409)
        return Response(report_bytes(run,fmt),content_type="application/json" if fmt=="json" else "text/markdown; charset=utf-8",
                        headers={"Content-Disposition":f'attachment; filename="report-{run_id[:8]}.{fmt}"'})

    @app.get("/evaluation")
    def evaluation():
        import csv
        from evaluation.labels import ROOT, samples_with_labels
        samples=samples_with_labels()
        with (ROOT/"fault-results.csv").open(encoding="utf-8-sig", newline="") as handle:
            recovery=[row for row in csv.DictReader(handle) if row["controlled_fault"]=="interruption"]
        import json
        real_path=ROOT/"three-real.json"
        real=json.loads(real_path.read_text(encoding="utf8")) if real_path.is_file() else None
        return render_template("evaluation.html",samples=samples,recovery=recovery,real=real,
                               confirmed=sum(bool(r["human_confirmed"]) for r in samples))

    @app.get("/evaluation/v2")
    def evaluation_v2():
        import json
        root=Path(__file__).resolve().parent/"evaluation"
        def read(name,default):
            path=root/name
            return json.loads(path.read_text(encoding="utf8")) if path.exists() else default
        split=read("v2-split.json",[])
        return render_template("evaluation_v2.html",result=read("v2-results.json",{}),
                               errors=read("v2-errors.json",[]),blind=read("v2-blind-review.json",[]),
                               split=split, ablations=read("v2-ablations.json",[]),
                               faults=read("v2-faults.json",[]),batch=read("v2-batch-results.json",[]))

    @app.get("/evaluation/v2/download/<name>")
    def v2_download(name):
        from flask import send_from_directory
        if name not in {"v2-results.json","v2-errors.json","v2-split.json","v2-blind-review.json","v2-ablations.json","v2-faults.json","v2-batch-results.json","v2-predictions.json"}:
            abort(404)
        return send_from_directory(Path(__file__).resolve().parent/"evaluation",name,as_attachment=True)

    @app.route("/evaluation/<sample_id>",methods=["GET","POST"])
    def label_sample(sample_id):
        from evaluation.labels import confirm, samples_with_labels, source_for
        sample=next((s for s in samples_with_labels() if s["id"]==sample_id),None)
        if not sample:
            abort(404)
        try:
            source=source_for(sample)
            if request.method=="POST":
                confirm(sample,request.form.get("label",""),request.form.get("reason",""),
                        [int(i) for i in request.form.getlist("indices")])
                return redirect(url_for("evaluation"),code=303)
        except ValueError as error:
            flash(str(error))
            return redirect(url_for("evaluation"),code=303)
        return render_template("label.html",sample=sample,source=source,decisions=DECISIONS)

    from evidence.v3_views import register
    register(app,flow)
    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=8765, load_dotenv=False)
