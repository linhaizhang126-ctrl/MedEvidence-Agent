"""V4 workbench actions and shared candidate ranking."""

import json
import re
from datetime import datetime, timezone

import httpx
from flask import abort, flash, redirect, request, url_for

from evaluation.v4.baselines import bm25_scores, tokens
from evaluation.v4.pubmed import SORTS, search
from .sources import retrieve
from .telemetry import measured
from .v4_screen import DEMO_MODEL, DEMO_PLAN, LocalModel, Plan, StructuredProvider, versioned_plan


def ranking_query(query):
    text = re.sub(r"\[[^\]]+\]", " ", query)
    return " ".join(re.sub(r"\b(?:AND|OR|NOT)\b", " ", text).split())


@measured("literature.rank")
def ranked_records(records, query):
    documents = {row["id"]: " ".join([row["title"], *(p["text"] for p in row["passages"])])
                 for row in records}
    scores = bm25_scores(ranking_query(query), documents)
    terms = set(tokens(ranking_query(query)))
    rows = sorted(records, key=lambda row: (-scores[row["id"]], row["id"]))
    return [
        {**row, "system_rank": rank, "bm25_score": scores[row["id"]],
         "bm25_terms": sorted(terms.intersection(tokens(documents[row["id"]])))}
        for rank, row in enumerate(rows, 1)
    ]


def acquire(run, snapshot=None):
    config = run["v4"]
    if run["mode"] == "demo" or snapshot is not None:
        records = retrieve("demo", run["query"]) if snapshot is None else snapshot
        total = len(records)
        records = records[:run["limit"]]
        metadata = {"query": run["query"], "total_count": total, "pages": [],
                    "sort": "synthetic" if snapshot is None else "snapshot",
                    "truncated": total > len(records), "page_size": config["page_size"]}
        found = [{**row, "original_rank": index} for index, row in enumerate(records, 1)]
    else:
        metadata = search(run["query"], limit=run["limit"], page_size=config["page_size"], sort=config["sort"])
        found = [{**row["article"], "original_rank": row["position"]} for row in metadata.pop("records")]
    metadata["system_query"] = ranking_query(run["query"])
    return ranked_records(found, run["query"]), metadata


def local_ready():
    try:
        LocalModel()
    except ValueError:
        return False
    return True


def register(app, flow, find_run):
    from .workflow import WorkflowError

    @app.post("/v4/runs")
    def create_v4():
        try:
            question = request.form.get("question", "").strip()
            mode = request.form.get("source", "demo")
            limit, page_size = (int(request.form.get(key, default)) for key, default in
                                (("limit", "6"), ("page_size", "3")))
            sort = request.form.get("sort", "best-match")
            if not question or len(question) > 1000 or mode not in {"demo", "live"}:
                raise ValueError("请输入 1–1000 字的研究需求并选择来源。")
            if not 1 <= limit <= 100 or not 1 <= page_size <= 100 or sort not in SORTS:
                raise ValueError("检索上限及页大小须为 1–100，排序选项须有效。")
            if mode == "demo":
                plan, model = DEMO_PLAN, DEMO_MODEL
            else:
                local = LocalModel()
                plan, model = local.propose(question), local.model
            config = {"draft": versioned_plan(plan, model), "page_size": page_size, "sort": sort}
            run_id = flow.create(mode, plan.query, question, limit=limit, question=question,
                                 independent=True, v4=config)
        except (ValueError, KeyError, TypeError, httpx.HTTPError, WorkflowError) as error:
            flash("本地模型未返回可用的标准，请检查模型和服务。"
                  if isinstance(error, (httpx.HTTPError, KeyError, TypeError)) else str(error)[:250])
            return redirect(url_for("home"), code=303)
        return redirect(url_for("run_detail", run_id=run_id), code=303)

    @app.post("/runs/<run_id>/v4-confirm")
    def confirm_v4(run_id):
        run = find_run(run_id)
        if not run.get("v4"):
            abort(404)
        try:
            groups = ("include", "exclude", "relevance")
            edited = {key: request.form.get(key, "") for key in
                      ("population", "intervention", "comparator", "outcome", "design", "query")}
            edited.update({key: [line.strip() for line in request.form.get(key, "").splitlines() if line.strip()]
                           for key in groups})
            plan = Plan.model_validate(edited)
            original = run["v4"]["draft"]
            confirmed = versioned_plan(plan, original["generator"])
            confirmed.update(draft_version=original["version"], edited=edited != original["plan"],
                             confirmed_utc=datetime.now(timezone.utc).isoformat())
            with flow.connection() as db:
                updated = db.execute(
                    """UPDATE runs SET payload=json_set(payload,'$.query',?,'$.v4.confirmed',json(?))
                       WHERE id=? AND stage='draft' AND json_extract(payload,'$.v4.confirmed') IS NULL""",
                    (plan.query, json.dumps(confirmed, ensure_ascii=False), run_id),
                )
                if updated.rowcount != 1:
                    raise WorkflowError("标准已锁定，请开新任务修改。")
                flow._event(db, run_id, "已确认纳排标准版本 " + confirmed["version"])
        except (ValueError, WorkflowError) as error:
            flash(str(error)[:250])
        return redirect(url_for("run_detail", run_id=run_id), code=303)

    @app.post("/runs/<run_id>/v4-execute")
    def execute_v4(run_id):
        run = find_run(run_id)
        if not run.get("v4"):
            abort(404)
        try:
            if run["stage"] == "draft":
                flow.execute(run_id)
            elif run["stage"] == "retrieved":
                if request.form.get("manual_pmid"):
                    flow.execute(run_id, manual=True, pmid=request.form["manual_pmid"])
                else:
                    provider = StructuredProvider(run["v4"]["confirmed"],
                                                  LocalModel() if run["mode"] == "live" and run["records"] else None)
                    flow.execute(run_id, provider=provider, pmid=request.form.get("pmid") or None)
        except (ValueError, WorkflowError) as error:
            flash(str(error))
        return redirect(url_for("run_detail", run_id=run_id), code=303)
