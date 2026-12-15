"""Metrics with all attempts in denominators and only persisted review referrals counted."""
from collections import Counter
import math
from statistics import mean


def divide(n,d):
    return n/d if d else None


def summarize(rows):
    matrix={label:Counter(r["prediction"] for r in rows if r["label"]==label) for label in ("include","exclude")}
    pos,neg=matrix.values()
    tp,tn=pos["include"],neg["exclude"]
    n=len(rows)
    positive=sum(pos.values())
    predicted=tp+neg["include"]
    seconds=sorted(r["seconds"] for r in rows if r["seconds"] is not None)
    decisions=Counter(r["prediction"] for r in rows)
    review=sum(r["queued"] for r in rows)
    return dict(n=n,accuracy=divide(tp+tn,n),precision=divide(tp,predicted),recall=divide(tp,positive),
        f1=divide(2*tp,predicted+positive),coverage=divide(predicted+decisions["exclude"],n),
        retained=divide(sum(r["label"]=="include" and (r["prediction"]=="include" or r["queued"]) for r in rows),positive),
        false_exclusion=divide(pos["exclude"],positive),review=divide(review,n),review_n=review,safe_exclusions=tn,
        safe_exclusion_fraction=divide(tn,n),counts=dict(decisions),matrix=matrix,
        failures=divide(decisions["failed"],n),known_cost=sum(r["cost"] for r in rows),
        per_document=divide(sum(r["cost"] for r in rows),n),mean_seconds=mean(seconds) if seconds else None,
        p95_seconds=seconds[math.ceil(.95*len(seconds))-1] if seconds else None)

