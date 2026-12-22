# MedEvidence-Agent v3.1.0

[中文](README.md) · [Setup and offline demo](docs/REPRODUCE.md) · [Third-party sources](THIRD_PARTY.md)

MedEvidence-Agent supports title and abstract screening for medical research. Researchers set a search query and eligibility criteria, inspect decisions and indexed passages, review records, and export a CSV evidence table.

## Latest local milestone: V6.0 (2026-12-22)

V6.0 was frozen locally at commit `4c491f2`. [Selected V6.0 core source](public-source/v6.0/README.md) is available (34 source and test files). This section reports results from the full local V4–V6 implementation; the runnable root remains V3.1.0 and the excerpt is not a standalone distribution.

- **Screening reliability:** V3 used 25 development records and 500 held-out records from 10 CLEF TAR 2019 topics (278 natural, 222 enriched), with 2,000 outcomes across four same-model strategies. Controlled two-tool screening improved Recall from 44.1% to 72.3% and F1 from 59.7% to 78.0% versus direct prompting. Later PICO-based draft criteria were not part of this comparison.
- **Feedback ranking:** TF-IDF and class-balanced logistic regression use human-confirmed labels. Two development topics, 8,766 records; one independent test topic, 10,209 records (681 positives). After freezing the policy, five natural cold-start simulations under the same 200-review budget (initial labels included) yielded mean Recall@200: BM25 2.94%, ASReview 3.3 default ELAS u5 12.42%, logistic regression 15.77% (+27.0% relative to ASReview default). This is one independent topic only; WSS@95 was not reached within the extended budget.
- **Reliability engineering:** On 200 synthetic records with 100 ms simulated processing delay, four workers increased throughput from 8.06 to 11.48 records/s (+42.4%) versus synchronous execution. All four expected recovery scenarios recovered without loss or duplication of committed records. MCP stdio, RBAC, independent dual review and conflict adjudication were locally exercised.
- **Observability:** In a three-round paired 32-record offline benchmark, synchronous tracing overhead was 35.6% and buffered export overhead 9.2%, relative to tracing disabled. Buffered spans can be lost before a forced shutdown flush. The full local repository passed 219 regression tests.

This is research screening assistance; the above do not establish clinical production performance or universal superiority. The paid V4 formal A/B comparison was not completed. See the [Chinese results summary](README.md) for the full latest comparison.

## Product design

The default B pipeline controls two tool stages: read numbered abstract passages and submit a proposed decision with evidence indices. The harness checks the schema, PMID, evidence indices and decision constraints. SQLite stores checkpoints; a bounded retry handles confirmed HTTP 429, with a fresh budget check and an eight-second wait cap. Ambiguous connection failures retain a cost reservation and move the affected record to manual review during recovery. The [diagram](README.md#b-方案与-agent-harness) depicts this path. Deep Agents was evaluated as V3 comparator C2. V3 comparator D applied second review to all records after development selection.

## Frozen evaluations

V2 used 100 development and 300 independent intervention-review records, with 900 formal attempts. Recall/F1 for A, B and C was 51.1%/65.3%, 69.6%/73.6%, and 37.0%/50.4%, respectively. V3 used a separate diagnostic-review split with 25 development records and 500 independent test records, for 2,000 formal outcomes. Compare methods within each split.

| V3 method | Precision | Recall | F1 | Special review queue | Execution failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| A direct model | 92.2% | 44.1% | 59.7% | 11.8% | 3.2% |
| B controlled two-tool | 84.6% | 72.3% | 78.0% | 8.4% | 3.2% |
| C2 Deep Agents | 87.5% | 55.9% | 68.2% | 14.8% | 3.6% |
| D second review of all records | 85.4% | 65.7% | 74.3% | 11.2% | 6.0% |

In the natural stratum, B retained 14 of 19 reference-positive records; C2 retained 17. The enriched stratum contains 194 reference-positive records out of 222, so overall results depend on sampling. B sent 42 cases to special review and recommended inclusion for another 182 cases. Eight evidence-support cases and 20 independent screening cases await human review.

All 91 selected historical V2 tool arguments were missing the outer closing delimiter. Offline replay repaired and validated 88; the evidence check stopped the remaining three. V3.1 accepted **139 passing offline tests** (133 retained plus six added), with 17 dependency deprecation warnings and zero new paid model calls. That acceptance is separate from the historical model experiments. See [V2 metrics](evaluation/v2-results.json), [V3 metrics](evaluation/v3/results.json), and [V3.1 acceptance](evaluation/v3_1-acceptance.txt).

## Run the synthetic recovery demo

Install dependencies using the [reproduction guide](docs/REPRODUCE.md), run `python app.py` and choose **演示故障恢复** in the [local UI](http://127.0.0.1:8765/). Continue screening, inspect indexed passages, review the three synthetic records and export the CSV.

![Historical evaluation dashboard](docs/historical-screenshot.png)

[Original code license](LICENSE)

[Synthetic recovery demo](docs/offline-demo.png)

## Public reproduction scope

The release includes historical aggregate metrics and per-document predictions. Failure and repair records expose outcome fields. Exact replay requires authorized local copies of the original arguments. Live data, blinded source abstracts and selected historical details require access through the data-card sources. Full live evaluations also require separate API authorization.

[Reproduction guide](docs/REPRODUCE.md)
