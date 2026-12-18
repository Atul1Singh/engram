# LoCoMo Temporal benchmark tracker

Status (as of 2026-10-29T06:40:19Z): the current-code run `20261028-locomo-v1` has completed the pilot (193/193) and validation (387/387), and is running the full stage. It has 1,610/15,387 evaluation rows and 625/5,882 dialogue turns recorded. The pilot and validation completed with errors; all 44 pilot and 86 validation errors are KG/hybrid+KG retrieval comparisons raising `AmbiguousEntityReferenceError`. The full stage has 358 such errors so far (179 per method). The full attempt ledger currently reconciles 5,360/5,360 attempts with no duplicate IDs, question-accounting mismatches, or trace archive failures. Four lifecycle attempts have unavailable usage; query-answer attempts have none. Both providers passed preflight; isolation checks passed; validation passed **271 checks** with one pytest configuration warning.

One full-stage ingestion block is incomplete: `conv-30`, checkpoint 8. A source extraction failed with `UngroundedExtraction: repeated source quotation requires an exact start offset`, leaving one INGEST event `DEAD` and three consolidation tasks pending; the saved diagnostic marks the checkpoint unverified. The controller has continued to later conversations. The final full-stage coverage status must account for this block rather than treating it as successfully ingested.

The graph comparison adapter calls `MemoryTools.graph_search` without handling `AmbiguousEntityReferenceError`; the native quality path catches this condition and reports insufficient evidence. Keep these comparison rows labelled as execution errors until a separately versioned adapter fix and rerun verifies the intended abstention behavior.

The previous run could not be resumed because four source files differed from its recorded manifest. This run uses a new run directory and image tag; the prior artifacts remain intact for comparison and audit.

## Agreed protocol

- Current Engram code and existing Muse Spark configuration; no historical before/after claim.
- Real isolated PostgreSQL, Temporal dispatcher/workers, Neo4j, and Redis; strict canonical ingestion with no synchronous fallback.
- Seed 42; pinned LoCoMo dataset and official scorer. Ingest chronological dialogue and supplied captions, never QA labels or supplied summaries/observations.
- Pilot: 25 canonical + 43 routing + 125 retrieval evaluations (193).
- Validation: 50 canonical + 87 routing + 250 retrieval evaluations (387).
- Full: 1,986 canonical + 3,471 routing + 9,930 retrieval evaluations (15,387).
- Fresh phase databases; checkpointed, independent, read-only queries. Headline answer scores use canonical QA only.
- Preserve native prompts, identity behavior and retry policies. Freeze source/configuration/images; resume only matching identities.
- Complete coverage without an overall spend/runtime cap; report estimates after smaller phases. Retain errors and explicitly label incomplete runs.

## Implementation checklist

- [x] Add stable ingestion request idempotency keys and validate accepted payloads on resume.
- [x] Resolve policy-versioned extraction and claim-review artifacts; keep historical legacy support.
- [x] Bind Temporal history collection/cache to exact workflow run IDs and fail closed on missing run identity.
- [x] Enforce strict Temporal configuration and capture policy/source-generation checkpoint evidence.
- [x] Measure unbounded database source content before report previews, by read and store.
- [x] Measure final SDK-submitted context, retrieved source spans, prompt sections and provider usage per attempt.
- [x] Separate repeated attempts, final-answer context, prepared-but-unsubmitted contexts and unknown measurements.
- [x] Export question and per-attempt token CSVs, HTML details and versioned metric definitions.
- [x] Validate instrumentation, resume, artifact policy compatibility and Temporal readiness/recovery.
- [x] Authenticate both configured model roles before starting benchmark workers or accepting dialogue; account for probe consumption separately.
- [x] Stop further ingestion/query submissions on runtime HTTP 401/403; allow diagnostics and retain failed-attempt evidence.
- [x] Refresh configured API-key values atomically on resume, without changing frozen endpoints, model policy or database credentials.
- [ ] Finish the current pilot, inspect measurement integrity and consumption, then run validation and full phases.

## Token measurement contract

Source counts use the pinned local `cl100k_base` tokenizer and are not provider billing. Provider-returned whole-request input/output usage remains authoritative. Section counts are non-additive across token boundaries and do not allocate provider billing.

Database measurements use complete returned readable content, exclude embedding/transport fields, and preserve repeated-read and distinct-content denominators. Submitted measurements are derived from captured SDK requests, after native formatting and truncation. Retain exact text/hash, source IDs where mapping is possible, and explicit partial/unavailable status. Do not equate retrieval with submission or infer discarded-token counts by subtracting differently formatted totals.

Every SDK attempt retains its own context count, including failures and retries. Transport failure does not prove provider receipt or billing. No generation call and unknown usage are distinct states. Retrieval-only evaluations have no answer-generation context. Earlier answerability/planning/support calls remain separate from the final answer-producing submission.

## Validation and execution log

- Initial exploration: historical full report is provisional (3,397/15,387 evaluations); historical pilot and validation completed under older policies.
- Installed pinned benchmark dependencies (`nltk==3.9.1`, `rouge-score==0.1.2`).
- Isolated PostgreSQL/Temporal validation: 236 passed, 2 skipped (unconfigured graph/Redis checks); includes four injected bookkeeping outages plus worker restart, terminated-workflow reconciliation, ingestion idempotency, claim verification and reprocessing.
- Follow-up benchmark/reporting and relevant unit validation: 213 passed, 2 skipped, including retention-safe artifact measurements.
- Subsequent isolated follow-up: 214 passed, 2 skipped. Final standalone benchmark suite: 158 passed, 8 service-dependent skips. Targeted new-module lint and whitespace checks passed.
- Frontier planning JSON also contains retrieved excerpts/evidence: these submissions are measured separately from answer contexts.
- Each run group now writes `execution_status.json`; each phase retains its 30-second `progress.json` heartbeat and detailed reports.
- Image tag `20261023-temporal-tokens-v1`: native, benchmark and scoring images built successfully; exact source and image identities verified.
- Initial full container validation: **254 passed** against the isolated PostgreSQL/Temporal/Neo4j/Redis stack. The pilot then stopped at the first session because provider requests returned HTTP 401. It accepted 18 source events and executed **0/193 evaluations**. Historical failed-run reports are retained in `benchmarks/results/lifecycle/20261023-temporal-tokens-v1/`.
- Revised guard validation: **175 passed, 8 service-dependent skips** locally. Host and container both rejected the configured model credential with HTTP 401.
- Final revised container validation: **271 passed** with no skipped checks (one pytest configuration warning). Results are retained in the revised run's `pilot/validation.json` and `pilot/validation.log`.
- Revised run: `benchmarks/results/lifecycle/20261023-temporal-tokens-v2/execution_status.json`. Its startup guard recorded `AUTHENTICATION_FAILED` after **one** SDK attempt, with **zero dialogue accepted**. Detailed sanitized diagnostics and separate probe usage are in `pilot/provider_preflight.json` and append-only SDK journals. Provider receipt/billing for failed requests remains unknown.
- The first run's data services were stopped and its volumes/reports retained. The revised data services were started only for validation and stopped afterward; benchmark workers and dataset ingestion have not started.
- The revised run's pending-question HTML/CSV reports were generated offline, without further model calls. They retain all 193 expected evaluations and explicitly mark execution incomplete. Unexecuted questions and unavailable token measurements are not benchmark quality results.
- Credential rotation: updated the configured private environment file and refreshed the matching run's model credential without changing source/configuration/image identity. Both native model roles passed: two SDK attempts, 429 provider input tokens and 646 provider output tokens (1,075 total). These probes are separate from benchmark consumption; the earlier rejected request remains recorded with unknown usage. The staged controller resumed in the same revised run directory.
- Resumed pilot: the required isolated validation matrix passed again (**271 passed**, one pytest configuration warning). Native Temporal worker/dispatcher are running, the first session's 18 dialogue events have STARTED dispatches, and model requests are returning successfully. The driver is waiting for canonical ingestion/projection readiness before checkpoint evaluation. These accepted turns are not completed QA evaluations.

## Credential refresh and staged execution

`OPENCODE_GO_API_KEY` is read from the configured private `.env` or secret store. A matching run can refresh the key without changing its processing policy. Both model roles must pass a new authenticated probe before ingestion is allowed. Keep the same model policy and authentication guard when resuming.

The revised harness uses the existing verified images with a fresh source manifest and run directory:

```bash
.venv/bin/python -m benchmarks.lifecycle --profile pilot-then-full \
  --config config.prod.yaml --image-tag 20261023-temporal-tokens-v1 \
  --run-dir benchmarks/results/lifecycle/20261023-temporal-tokens-v2
```

The controller advances through pilot, validation and full only when integrity checks pass. `execution_status.json` records stage status and machine-readable blocking reasons; each phase's `progress.json` retains the heartbeat. A failed probe or phase remains incomplete.

## Completion criteria

Instrumentation tests and relevant ingestion tests pass. Exact Temporal run status, checkpoint integrity, state immutability, isolation and provider accounting verify before phase advancement. Report every expected evaluation, all errors, provenance limits and unknown usage. Deliver HTML/Markdown, canonical and technical CSVs, token-attempt CSV, lossless traces, workflow evidence and source/configuration/image manifests. Progress heartbeat: 30 seconds; provisional reports at evaluation boundaries approximately every five minutes.
