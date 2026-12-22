"""Topic-level binary screening, ranking, and operational metrics."""

import math
import random
from statistics import mean


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def ranking(labels, ordered, *, ks=(10, 50), target=0.95):
    """Score an ordered subset of a fully judged candidate pool."""
    if not labels or any(type(value) is not int or value not in (0, 1)
                         for value in labels.values()):
        raise ValueError("A nonempty pool of binary reference labels is required")
    if len(set(ordered)) != len(ordered) or set(ordered) - labels.keys():
        raise ValueError("Ranked IDs must be unique members of the pool")
    if not 0 < target <= 1 or any(type(k) is not int or k <= 0 for k in ks):
        raise ValueError("Invalid recall target or cutoff")
    positives = sum(labels.values())
    hits = 0
    curve = [0]
    precision_sum = 0.0
    required = None
    for rank, record in enumerate(ordered, 1):
        if labels[record]:
            hits += 1
            precision_sum += hits / rank
            if required is None and hits / positives >= target:
                required = rank
        curve.append(hits)

    def ndcg(k):
        observed = sum(labels[record] / math.log2(rank + 2)
                       for rank, record in enumerate(ordered[:k]))
        ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, positives)))
        return ratio(observed, ideal)

    result = {
        "n": len(labels), "positives": positives, "ranked": len(ordered),
        "ndcg@10": ndcg(10), "ndcg@r": ndcg(positives),
        "ap": ratio(precision_sum, positives), "target_recall": target,
        "reviews_to_target": required, "target_reached": bool(required) if positives else None,
        "wss": target - required / len(labels) if required is not None else None,
        "cumulative_hits": curve,
    }
    for k in ks:
        found = curve[min(k, len(ordered))]
        result[f"precision@{k}"] = found / min(k, len(labels))
        result[f"recall@{k}"] = ratio(found, positives)
    return result


def classification(labels, predictions):
    if not labels or any(type(value) is not int or value not in (0, 1)
                         for value in labels.values()):
        raise ValueError("A nonempty pool of binary reference labels is required")
    if predictions.keys() - labels.keys() or any(
        p is not None and (type(p) is not int or p not in (0, 1))
        for p in predictions.values()
    ):
        raise ValueError("Predictions must use pool IDs and 0, 1, or null")
    counts = dict.fromkeys(("tp", "tn", "fp", "fn", "failed_positive", "failed_negative"), 0)
    for record, actual in labels.items():
        prediction = predictions.get(record)
        if prediction is None:
            cell = "failed_positive" if actual else "failed_negative"
        elif actual:
            cell = "tp" if prediction else "fn"
        else:
            cell = "fp" if prediction else "tn"
        counts[cell] += 1
    return {**counts, **classification_scores(counts)}


def classification_scores(counts):
    tp, tn, fp, fn, failed_p, failed_n = (
        counts[key] for key in ("tp", "tn", "fp", "fn", "failed_positive", "failed_negative")
    )
    return {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn + failed_p),
        "f1": ratio(2 * tp, 2 * tp + fp + fn + failed_p),
        "specificity": ratio(tn, tn + fp + failed_n),
        "coverage": ratio(tp + tn + fp + fn, sum(counts.values())),
    }


def classification_summary(topics):
    scores = [classification(labels, predictions) for labels, predictions in topics.values()]
    counts = {key: sum(row[key] for row in scores)
              for key in ("tp", "tn", "fp", "fn", "failed_positive", "failed_negative")}
    micro = classification_scores(counts)
    return {"by_topic": dict(zip(topics, scores)), "micro": {**counts, **micro},
            "macro": {key: topic_macro([row[key] for row in scores]) for key in micro}}


def retrieval_coverage(reference, retrieved):
    """End-to-end retrieval with incomplete relevance judgments."""
    if not reference or any(type(label) is not int or label not in (0, 1)
                            for label in reference.values()):
        raise ValueError("Binary reference judgments are required")
    if len(retrieved) != len(set(retrieved)):
        raise ValueError("Retrieved IDs must be unique")
    hits = sum(reference.get(record) == 1 for record in retrieved)
    judged = sum(record in reference for record in retrieved)
    unknown = len(retrieved) - judged
    return {
        "retrieved": len(retrieved), "known_relevant_retrieved": hits,
        "unjudged_retrieved": unknown, "judged_precision": ratio(hits, judged),
        "known_positive_recall": ratio(hits, sum(reference.values())),
        "precision_bounds": [ratio(hits, len(retrieved)), ratio(hits + unknown, len(retrieved))],
    }


def operational(attempts):
    """Each counted attempt includes explicit applicability and observed outcomes."""
    latencies = sorted(attempt["seconds"] for attempt in attempts)
    costs = [attempt["cost_cny"] for attempt in attempts]
    if any(not math.isfinite(s) or s < 0 for s in latencies) or any(
        c is not None and (not math.isfinite(c) or c < 0) for c in costs
    ):
        raise ValueError("Invalid latency or cost")
    totals = {"attempts": len(attempts)}
    for key in ("json", "tool", "citation"):
        counts = [attempt[key] for attempt in attempts]
        if any(type(ok) is not int or type(n) is not int or not 0 <= ok <= n
               for ok, n in counts):
            raise ValueError("Invalid successful/eligible counts")
        passed, eligible = sum(ok for ok, _ in counts), sum(n for _, n in counts)
        totals.update({f"{key}_passed": passed, f"{key}_eligible": eligible,
                       f"{key}_rate": ratio(passed, eligible)})
    if any(type(attempt["failed"]) is not bool for attempt in attempts):
        raise ValueError("Attempt failure status must be explicit")
    return {
        **totals,
        "failure_rate": ratio(sum(attempt["failed"] for attempt in attempts), len(attempts)),
        "mean_seconds": mean(latencies) if latencies else None,
        "p95_seconds": latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None,
        "known_cost_cny": sum(value for value in costs if value is not None),
        "unknown_cost_attempts": sum(value is None for value in costs),
    }


def topic_macro(values, *, seed=20261221, draws=2000):
    """Percentile bootstrap over evaluable topics, with explicit denominator."""
    observed = [value for value in values if value is not None]
    if draws < 1:
        raise ValueError("Bootstrap requires at least one draw")
    rng = random.Random(seed)
    n = len(observed)
    distribution = sorted(mean(rng.choices(observed, k=n)) for _ in range(draws)) if n >= 2 else []
    return {
        "mean": mean(observed) if n else None,
        "topics": n, "undefined_topics": len(values) - n,
        "bootstrap_95": ([distribution[int(0.025 * (draws - 1))],
                          distribution[int(0.975 * (draws - 1))]] if distribution else None),
    }
