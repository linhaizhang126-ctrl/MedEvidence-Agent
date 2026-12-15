"""Derive the release dashboard from the frozen, per-paper V3 artifacts."""
from collections import Counter, defaultdict

from evaluation.v3_metrics import summarize


def dashboard(read):
    split = read("split.json", [])
    rows = [r for r in read("predictions.json", []) if r["run"].startswith("v3/test/")]
    history = read("historical-failures-redacted.json", [])
    result = read("results.json", {})
    panels = {}
    for key, title in (("all", "全部"), ("natural", "自然抽样"), ("enriched", "富集抽样")):
        panel = [r for r in split if key == "all" or r["stratum"] == key]
        if not panel:
            continue
        ids = {r["id"] for r in panel}
        by_mode = defaultdict(list)
        for row in rows:
            if row["id"] in ids:
                by_mode[row["run"].split("/")[2]].append(row)
        groups = {}
        for mode, sample in sorted(by_mode.items()):
            metrics = summarize(sample)
            metrics.update(
                pending=sum(r["prediction"] == "include" or r["queued"] for r in sample),
                false_excluded=metrics["matrix"]["include"]["exclude"],
                retained_positive=sum(r["label"]=="include" and (r["prediction"]=="include" or r["queued"]) for r in sample),
                errors=Counter(r["error"] for r in sample if r["error"]),
            )
            groups[mode] = metrics
        panels[key] = dict(title=title, papers=len(panel), positive=sum(r["label"]=="include" for r in panel), groups=groups)
    overall = panels.get("all", {}).get("groups", {})
    return dict(papers=len(split), trials=len(rows), panels=panels, history=len(history),
        repaired=sum(r["repair"] and r["decision"] is not None for r in history),
        rejected=sum(r["repair"] and r["decision"] is None for r in history),
        a=overall.get("A"), b=overall.get("B"), paired=result.get("paired", []), d=result.get("D","all"))
