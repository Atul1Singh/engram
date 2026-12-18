# Engram LongMemEval_S benchmark

This runner measures native Engram ingestion and answers on the official cleaned
LongMemEval_S histories. Each question gets an isolated tenant. User and assistant
messages retain their roles; gold answers, question types, evidence labels and
abstention labels never enter ingestion or answer generation.

It reuses the LoCoMo lifecycle infrastructure: private Docker Compose services,
native Temporal dispatch and workers, projection readiness, snapshots, read-only
queries, store/model traces, token measurements and append-only recovery journals.
Production APIs, prompts and memory policies are unchanged.

## Run

Use the repository virtual environment, Docker Compose and the configured model
credentials in the ignored `.env` file. `config.prod.yaml` currently references
`OPENCODE_GO_API_KEY` for both Core and Frontier. `OPENAI_API_KEY` is needed only
if a selected configuration uses it or outputs are independently rescored.

```bash
.venv/bin/python -m benchmarks.longmemeval prepare-data
.venv/bin/python -m benchmarks.longmemeval run \
  --profile pilot --config config.prod.yaml --build \
  --image-tag longmemeval-v1 \
  --run-dir benchmarks/results/longmemeval/v1-pilot
```

Preparation downloads approximately 277 MB to ignored `data/longmemeval`, resolves
the upstream revision, computes SHA-256 and indexes one history per file. For a
previously downloaded release, use `prepare-data --source <file>`. Optional
`--revision` and `--sha256` pin a specific release. The prepared manifest records
dataset identity and every indexed file checksum.

The released histories include repeated source session IDs and sessions dated
after the question. All supplied history is preserved. Native session identities
use occurrence positions; evidence metrics use original source IDs. The manifest
and summary disclose both conditions without rewriting the benchmark.

Profiles use seed 42 and seven disjoint groups: six non-abstention question types
and abstention. Pilot selects five per group (35 questions/210 evaluations),
validation selects ten (70/420), and full selects all 500 (3,000 evaluations).
Pilot is a subset of validation. `--profile pilot-then-full` runs all three in
separate directories. Full histories, including distractor sessions, are ingested
even for pilot questions. Oracle, M and V2 are not included.

Each question runs one native answer and five retrieval-only comparisons: BM25,
vector, hybrid, graph and hybrid plus graph. Comparisons request 20 candidates and
reuse native RRF (60), hydration, verification and packing. They generate no answers.

Resume with the same command, directory and tag, omitting `--build`. Stop the old
private worker, dispatcher and driver first if the controller was interrupted.
Dataset, source, image, configuration, selected IDs and judge policy must match.
Stable event keys and journals preserve accepted ingestion and finished questions.
Incomplete source histories are never queried. Private volumes remain for diagnosis.

The default query session is empty. All history sessions have been committed and
are eligible as past sessions. Every variant restores the same final checkpoint,
clears disposable caches and verifies PostgreSQL/Neo4j fingerprints. No gold-label
based routing or active-session checkpoints are used. `question_date` is injected
into the deterministic planner clock and prefixed to the submitted question;
operational clocks and native ingestion assertion timestamps are unchanged.

## Scoring and reports

The judge uses the configured Frontier provider/model, separately from Engram
generation. The pinned upstream category-specific prompts and `yes` verdict
interpretation are preserved. Provider-compatible temperature and output budget
come from Frontier configuration. Results are labeled **LongMemEval accuracy with
configured Frontier judge**, rather than official GPT-4o results. The manifest
records the exact settings and upstream source revision/license.

```bash
# Retry missing judge scores without repeating ingestion or native answers.
.venv/bin/python -m benchmarks.longmemeval score --run-dir <phase-directory>

# Regenerate reports offline; no model calls.
.venv/bin/python -m benchmarks.longmemeval report --run-dir <phase-directory>
```

Open `summary.html` and `question_report.html`. `management.csv` and its compact
export link full question HTML/JSON, original history, reference/rubric, native
answer, comparison traces, judge verdict, database reads and exact model requests.
`technical.csv`, `model_calls.csv`, `token_attempts.csv`, `retrieval_comparisons.json`
and `accounting.json` support analysis. `hypotheses.jsonl` exports successful native
outputs as `question_id`/`hypothesis` for upstream-compatible independent rescoring.

To watch a run from the machine running the benchmark:

```bash
.venv/bin/python -m benchmarks.longmemeval.live --run-dir <phase-directory>
```

Open `http://127.0.0.1:8771` to see progress and model attempts as they are recorded.
Question pages show full store results, local token counts for each read, submitted
memory context, exact SDK requests, raw returned text, and the final Engram answer.
The model attempt list includes ingestion, planning, generation, judging and retries.

`metrics.html`, `metrics.json`, and `metrics.csv` show normalized exact match,
token precision, recall and F1, ROUGE-L F1, and ranked retrieval diagnostics when
session attribution is exact. Review their formulas and sample counts in the metrics
page. Abstention uses the judge rubric. Use `--export-metrics` to save metrics while
watching a run whose pinned controller predates these exports.

Accuracy uses native questions only; operational failures count as incorrect and
never earn abstention credit. Missing judge scores make reporting incomplete.
Reports include per-group, macro, non-abstention and abstention accuracy, plus
question-level bootstrap intervals. Provisional figures retain full denominators.

Evidence diagnostics use session labels and, where exact message provenance is
available, `has_answer` turn labels. Abstention questions are excluded from recall
aggregates. Derived evidence without complete lineage yields labeled lower bounds.
Native multi-stage retrieval is not a globally ranked session list: its ranked
metrics are unavailable. Delivered source-text matches are conservative lower
bounds; database returns alone do not establish delivery to the answer model.

Ingestion, query, judge and preflight provider usage are separate. Retries and
interrupted submissions remain counted; unknown billing is not zero. Local
`cl100k_base` content/context counts are separate from provider billing. Unknown
final-answer context linkage stays unavailable. Report regeneration verifies
archive checksums and makes no model calls.

Missing coverage, state proofs, required context measurements, validation, or
scoring blocks completion. Low accuracy is a measured result. Fully covered runs
with operational query failures are `COMPLETE_WITH_ERRORS`. `--skip-validation`
is for development and leaves the run unpublishable.

## Validation

### Continue after an engine repair

Use a new directory and image tag when engine fixes change the pinned extraction
policy. This preserves the original experiment's files while advancing the same
private stores and Temporal namespace through explicit native reprocessing:

```bash
.venv/bin/python -m benchmarks.longmemeval.repair \
  --source benchmarks/results/longmemeval/v1-pilot \
  --run-dir benchmarks/results/longmemeval/repair-v2-pilot \
  --image-tag longmemeval-repair-v2 --build
```

The original private workers and controller must be stopped first. Successful
source ingestion and session commits are reused. Failed or policy-mismatched
sources receive native reprocessing generations; their old failures and exact
Temporal histories remain recorded. Failed consolidation tasks receive new
dispatch generations. Only explicitly superseded source generations are excluded
from readiness; projection failures still block readiness.

Verified terminal histories are inherited from the source run. If the server's
retention has removed an uncached inherited history, only an exact workflow/run
pair captured as COMPLETE in the pre-repair canonical ledger can qualify for
reuse. Its historical timing is labeled unavailable, and current PostgreSQL and
Neo4j revision checks still apply. Fresh repair workflows require full Temporal
verification. This is explicitly a repair continuation, not a fresh ingestion
latency measurement.

Every question is evaluated again with the repaired engine, and only new results
enter its scores. The repair manifest records source identity, prior usage and
the unchanged question selection. Retries are bounded per policy/task. An
exhausted provider quota stops the controller instead of continuing through the
remaining questions. Resume the repair with the same command without `--build`.

Reported accuracy stays unavailable while evaluation coverage is incomplete;
`observed_judged_accuracy` describes only the scored subset.

```bash
.venv/bin/python -m pytest tests/benchmarks/test_longmemeval.py -q
```

The run command also executes the lifecycle regression and PostgreSQL/Neo4j
integration checks in the private stack. No production database is selected.

Upstream: https://github.com/xiaowu0162/LongMemEval

Dataset: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
