# Engram on LongMemEval-S

## Summary

**December 5, 2026 — Preflight interrupted. No benchmark score.** Engram
attempted two of the 500 official cases. It completed or explicitly skipped 20
of the 22 submitted ingest events before OpenCode Go connection errors stopped
both histories. No official predictions or grades were produced in that attempt.
The two histories were restarted from their saved checkpoints after the failed
consolidation tasks were requeued. The GPT-4o judging stage still requires an
OpenAI API key.

## Configuration

| Component | Configuration |
|---|---|
| Engram source | GitHub `main` at `4901e63cb36038b2012b2b1a6ce3b97fa67d0495` plus the local benchmark harness |
| Core and Frontier models | `muse-spark-1.3-contributor` through OpenCode Go |
| Retrieval | L0 enabled, maximum depth L4, L1 vector limit 12 |
| Storage | PostgreSQL 16.6, Neo4j 5.24 Community, Redis 7, isolated filesystem and Docker volumes |
| Embedding model | `BAAI/bge-small-en-v1.5` |
| Dataset | [Official cleaned LongMemEval-S at `98d7416`](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/blob/98d7416/longmemeval_s_cleaned.json), SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` |
| Judge | [Official QA evaluator at `9e0b455`](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py), configured for `gpt-4o-2024-08-06` |

The validated dataset has 500 questions, including 30 abstention cases. It
contains 23,867 history sessions and produces 124,371 Engram ingest payloads.
The question counts are 70 single-session user, 56 single-session assistant,
30 single-session preference, 78 knowledge update, 133 multi-session, and 133
temporal reasoning. Abstention cases are included in those counts.

## Method

The [runner](../benchmarks/run_longmemeval.py) creates a separate tenant for each
question and replays every session in timestamp order, with ties following
dataset order. Sorting affected 211 histories. Four source turns exceeded
Engram's per-turn limit after adding the date, so the adapter split their text
into consecutive inputs without truncation. Roles, sessions, and dates remain
attached to the replay.

Each question runs after its accepted events are indexed or skipped by Engram's
write gate and tenant consolidation has settled. Engram sees the dated history
and the dated question. Reference answers and abstention flags are reserved for
grading. The report will use the official answer judge for accuracy by question
type and for abstention. Engram's query response supplies retrieval diagnostics
but lacks a ranked list of evidence sessions, so this protocol omits recall
metrics.

## Measured results

| First preflight attempt | Result |
|---|---:|
| Dataset cases attempted | 2 / 500 |
| Ingest events accepted | 22 |
| Ingest events indexed | 16 |
| Write-gate skips | 4 |
| Failed ingest events | 2 |
| Accepted-to-terminal ingest latency, p50 / p95, 20 events | 13.173 s / 28.386 s |
| Official answers / grades | 0 / 0 |
| Overall, per-type, and abstention accuracy | Unmeasured |

The answerable case `e47becba` and the abstention case `0862e8bf_abs` stopped
during ingest. The first failure reached the provider connection error path.
The second was rejected while the Core circuit breaker was open. Five overview
tasks also failed for the two benchmark tenants. Those tasks were put back in
the queue, and the runner resumed using the same event IDs and tenants. On
retry, the previously failed event for `e47becba` was skipped by the write gate
and the previously failed event for `0862e8bf_abs` was indexed. Both histories
continued ingest after that point.

A later checkpoint write hit a disk-space error. The saved checkpoints contained
78 indexed events, 40 write-gate skips, and two unfinished events. After disk
space became available, a restart timed out waiting for Engram readiness. Redis
connections were timing out and Docker's service status command returned EOF.
The checkpoints are available for another resume. No official answer or grade
had been produced at that point.

PostgreSQL migrations and Engram initialization passed. The readiness endpoint
passed, the live Muse Spark smoke test passed, and a tenant could read its own
event while the other tenant received HTTP 404. All 215 Engram unit tests
passed, including checks for dated replay, long turns, projection readiness,
and ungraded result handling.

A separate synthetic probe indexed the fact that the user's dog is named
Juniper in 8.154 seconds. The query finished in 0.138 seconds, reached L4, and
returned an insufficient-evidence response after verifying zero candidates.
This observed retrieval failure is outside the 500 official cases.

## Reproduction and run evidence

From the repo root, install the project and the evaluator dependencies. The
commands use the local `.env` file for credentials and put dataset files, model
caches, and results under ignored paths.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]' backoff tqdm
mkdir -p data/longmemeval
curl -fsSL 'https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416/longmemeval_s_cleaned.json' \
  -o data/longmemeval/longmemeval_s_cleaned.json
curl -fsSL 'https://raw.githubusercontent.com/xiaowu0162/LongMemEval/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py' \
  -o data/longmemeval/evaluate_qa.py
docker compose --env-file .env -f benchmarks/longmemeval.compose.yml up -d --wait
```

In the server shell, keep the checked-in Engram model and retrieval settings and
point only the storage at the benchmark instance.

```bash
sed -e 's|./data/mem|./data/longmemeval/mem|' \
    -e 's|bolt://localhost:7687|bolt://127.0.0.1:57687|' \
    -e 's|redis://localhost:6379|redis://127.0.0.1:56379|' \
    config.yaml > data/longmemeval/config.yaml
set -a
source .env
set +a
export ENGRAM_CONFIG_PATH=./data/longmemeval/config.yaml
export ENGRAM_DATABASE_URL="postgresql://engram_app:${ENGRAM_DB_PASSWORD}@127.0.0.1:55432/engram"
export HF_HOME="$PWD/data/longmemeval/hf"
.venv/bin/python -m engram.cli migrate
.venv/bin/python -m engram.cli init
.venv/bin/uvicorn engram.api.app:app --host 127.0.0.1 --port 58000
```

With the server ready, run the full benchmark from a second shell with both
`OPENCODE_GO_API_KEY` and `OPENAI_API_KEY` configured in `.env`. The default
command grades the first two cases before running the rest. Reuse the same
output directory and storage to resume after an interruption. For ungraded
preflight only, add `--preflight-only --predict-only`.

```bash
set -a
source .env
set +a
.venv/bin/python -m benchmarks.run_longmemeval
```

- First attempt snapshot — [summary](../data/longmemeval/attempt-1/summary.json) and [case rows](../data/longmemeval/attempt-1/rows.jsonl).
- Resumable run — [manifest](../benchmarks/results/longmemeval/run.json), [case checkpoints](../benchmarks/results/longmemeval/cases), and [latest summary](../benchmarks/results/longmemeval/summary.json).
- Live evidence — [Engram server log](../data/longmemeval/engram.log) and [synthetic probe](../data/longmemeval/synthetic-smoke.json).
