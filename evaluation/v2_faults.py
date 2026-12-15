"""Repeat controlled fixtures; record observations, not production rates."""
import json
from pathlib import Path
from time import perf_counter
from .faults import exercise

ORDER=("tool_timeout","429","bad_json","bad_index","missing_abstract","interruption",
       "duplicate_execution","illegal_parameter","injection","budget")


def main():
    rows=[]
    for repeat in range(5):
        for name in ORDER:
            for mode in "BC":
                start=perf_counter()
                outcome,first=exercise(mode,name)
                rows.append(dict(repeat=repeat,mode=mode,fault=name,outcome=outcome,first_paper_executions=first,
                                 recovery_success=(outcome=="finished") if name=="interruption" else None,
                                 duplicate_first_calls=max(first-1,0) if first is not None else None,
                                 seconds=perf_counter()-start,paid_requests=0,cost=0))
    Path(__file__).with_name("v2-faults.json").write_text(json.dumps(rows,indent=2),encoding="utf8")


if __name__=="__main__":main()
