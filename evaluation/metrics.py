def score(trials):
    """Accuracy includes abstentions as misses against binary gold; also report coverage."""
    eligible = [r for r in trials if r.get("human_confirmed") and r.get("reference_label") in {"include","exclude"}]
    covered = [r for r in eligible if r.get("decision") in {"include","exclude"}]
    tp = sum(r["reference_label"] == r.get("decision") == "include" for r in eligible)
    pred = sum(r.get("decision") == "include" for r in eligible)
    gold = sum(r["reference_label"] == "include" for r in eligible)
    correct = sum(r["reference_label"] == r["decision"] for r in covered)
    def ratio(n,d):
        return n/d if d else None
    return {"gold_n":len(eligible),"coverage":ratio(len(covered),len(eligible)),
            "accuracy":ratio(correct,len(eligible)),"precision":ratio(tp,pred),"recall":ratio(tp,gold),
            "f1":ratio(2*tp,pred+gold),"covered_accuracy":ratio(correct,len(covered))}


def operational(events, rows):
    """Observable event totals. Partial usage is explicitly labelled."""
    from collections import Counter
    counts=Counter(e["event"] for e in events)
    responses=[e for e in events if e["event"]=="model_response_received"]
    passages=[(p,row["passages"]) for row in rows for p in row["evidence"]]
    def fraction(n,d):
        return {"numerator":n,"denominator":d,"value":n/d if d else None}
    attempts=counts["model_request_started"]
    return {"requests":attempts,"responses":len(responses),
            "input_tokens_reported":sum(e.get("input_tokens") or 0 for e in responses),
            "output_tokens_reported":sum(e.get("output_tokens") or 0 for e in responses),
            "usage_complete":len(responses)==attempts and all(e.get("input_tokens") is not None and e.get("output_tokens") is not None for e in responses),
            "response_time_ms_mean":sum(e["duration_ms"] for e in responses)/len(responses) if responses else None,
            "tools":fraction(counts["tool_execution_completed"],counts["tool_call_requested"]),
            "source_location":fraction(sum(p in source for p,source in passages),len(passages)),
            "semantic_support":None,"provider_bill_cny":None,"final_review_events":counts["run_completed"]}

def cohort_metrics(tasks, recoveries=(), reviewed_citations=(), bills=()):
    """One row per attempted task. None denotes an unobserved measurement."""
    def fraction(values):
        return {"numerator":sum(values),"denominator":len(values),
                "value":sum(values)/len(values) if values else None}
    durations = [t["duration_seconds"] for t in tasks if t.get("stage")=="complete"
                 and t.get("duration_seconds") is not None]
    known_actions = [t["human_actions"] for t in tasks if t.get("human_actions") is not None]
    return {
        "completion":fraction([t.get("stage")=="complete" for t in tasks]),
        "recovery":fraction([r["recovered"] for r in recoveries]),
        "semantic_support":fraction([c["supported"] for c in reviewed_citations if c.get("supported") is not None]),
        "completed_mean_seconds":sum(durations)/len(durations) if durations else None,
        "duration_observations":len(durations),
        "known_human_actions":sum(known_actions) if known_actions else None,
        "human_action_observations":len(known_actions),
        "verified_cost_cny":sum(b["cny"] for b in bills) if bills else None,
        "verified_bill_entries":len(bills),
    }
