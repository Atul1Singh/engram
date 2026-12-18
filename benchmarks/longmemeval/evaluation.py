"""Native evaluation and retrieval comparisons on separately restored checkpoints."""

from __future__ import annotations

import json
import time
import uuid

from benchmarks.lifecycle.adapter import compare, readonly_context, session_id, use_tenant
from benchmarks.lifecycle.ledger import append, append_trace, atomic, read, safe
from benchmarks.lifecycle.observer import Trace, capture, error_info, summarize_usage
from benchmarks.lifecycle.retrieval_report import question_retrieval
from benchmarks.lifecycle.snapshot import fingerprint, restore
from benchmarks.lifecycle.token_accounting import summarize as context_tokens

from . import evaluation_methods
from .adapter import Provenance
from .dataset import date
from .metrics import recall


def evidence(trace, provenance, comparison=None):
    retrieved, delivered, turns = [], [], []
    exact = True
    model_texts = [e.get("text", "") for e in trace.events if e["kind"] == "model_context"]
    for event in trace.events:
        if event["kind"] != "tool" or "result" not in event:
            continue
        result = event["result"]
        if isinstance(result, dict) and "text" in result:
            found, found_turns, known = provenance.context(result)
            retrieved.extend(found)
            exact = exact and known if result.get("text") else exact
            if result.get("text") and any(result["text"] in text for text in model_texts):
                delivered.extend(found)
                turns.extend(found_turns)
        elif isinstance(result, list) and result and isinstance(result[0], list):
            found, known = provenance.rows(result[0])
            retrieved.extend(found)
            exact = exact and known
            for row in result[0]:
                row = safe(row)
                text = row.get("body") or row.get("text") or ""
                if text and any(text in context for context in model_texts):
                    ids, _ = provenance.row(row)
                    delivered.extend(ids)
    if comparison is not None:
        retrieved, exact = provenance.rows(comparison[0])
        delivered, packed_exact = provenance.rows(comparison[1])
        return retrieved, delivered, [], exact, packed_exact
    # Native tools run in stages, not a single ranked session retrieval.
    return list(dict.fromkeys(retrieved)), list(dict.fromkeys(delivered)), turns, False, False


def evaluate(state, history, directory, progress):
    from benchmarks.lifecycle.preflight import check_provider_access
    from engram.retrieval.orchestrator import run_query
    from engram.retrieval.planner import AdaptivePlanner

    manifest = json.loads((directory / "run_manifest.json").read_text())
    checkpoint = directory / "checkpoints" / history.id / "completed.json.gz"
    done = {r["evaluation_id"] for r in read(directory / "result_rows.jsonl")}
    records = read(directory / "provenance" / f"{history.id}.jsonl")
    expected_sessions = {session_id(history.id, s) for s in history.sessions}
    for method in evaluation_methods(manifest.get("profile")):
        key = f"{history.id}:{method}"
        if key in done:
            continue
        check_provider_access(directory)
        data = restore(state, checkpoint)
        tid = use_tenant(state, history.id)
        if any(
            r.get("session_id") not in expected_sessions
            for r in data["postgres"].get("events", [])
            if r.get("session_id")
        ):
            raise RuntimeError("Unexpected source session in checkpoint")
        provenance = Provenance(data, records, history)
        before = fingerprint(state, tid)
        trace = Trace(
            f"{key}:{uuid.uuid4().hex}", evaluation_id=key, qa_id=history.raw["question_id"]
        )
        append(
            directory / "evaluation_attempts.jsonl",
            {"evaluation_id": key, "trace_id": trace.identity, "state": "STARTED"},
        )
        result, comparison, error, started = None, None, None, None
        with capture(trace):
            try:
                with readonly_context(state, tid) as ctx:
                    now = date(history.raw["question_date"])
                    ctx.planner = AdaptivePlanner(
                        now=lambda now=now: now,
                        max_candidates=ctx.cfg.retrieval.max_l1_vector_results
                        if method == "native"
                        else 20,
                    )
                    query_sid = f"longmemeval-query-{history.id}"
                    started = time.perf_counter()
                    if method == "native":
                        result = run_query(
                            ctx,
                            session_id=query_sid,
                            query=history.submitted_query,
                            on_step=trace.step,
                        )
                    else:
                        plan = ctx.planner.plan(history.submitted_query, core=None)
                        comparison = compare(ctx, plan, method, tid, query_sid)
            except Exception as failure:
                error = error_info(failure)
                trace.emit("query_error", error=error)
        latency = (time.perf_counter() - started) * 1000 if started is not None else None
        after = fingerprint(state, tid)
        if before != after:
            atomic(
                directory / "state_mutation.json",
                {"evaluation_id": key, "before": before, "after": after},
            )
            raise RuntimeError("Semantic state changed during evaluation")
        retrieved, delivered, turns, exact, packed_exact = evidence(trace, provenance, comparison)
        raw = history.raw
        metadata = safe(result.retrieval_metadata) if result else {}
        producing_ops = [
            e.get("operation_id")
            for e in trace.events
            if e["kind"] == "provider_result"
            and e.get("method") == "answer"
            and isinstance(e.get("result"), dict)
            and e["result"].get("verdict") == "ANSWER"
            and result
            and e["result"].get("answer") == result.answer
        ]
        final_calls = [
            c for c in trace.calls if producing_ops and c.get("operation_id") == producing_ops[-1]
        ]
        final_counts = [
            c.get("context_measurement", {}).get("submitted_context_tokens") for c in final_calls
        ]
        final_context = (
            sum(final_counts) if final_counts and all(v is not None for v in final_counts) else None
        )
        if (metadata.get("answer_mode") or "").startswith("deterministic"):
            final_context = 0
        gold_turns = [
            f"s{s}:t{i}"
            for s, (_, (_, _, messages)) in enumerate(history.ordered_sessions, 1)
            for i, message in enumerate(messages)
            if message.get("has_answer")
        ]
        row = {
            "schema_version": 1,
            "evaluation_id": key,
            "trace_id": trace.identity,
            "conversation_id": history.id,
            "question_id": raw["question_id"],
            "method": method,
            "question_type": raw["question_type"],
            "abstention": history.abstention,
            "question": raw["question"],
            "submitted_query": history.submitted_query,
            "question_date": raw["question_date"],
            "gold_answer": raw["answer"],
            "prediction": result.answer if result else None,
            "status": "FAILED" if error else "COMPLETE",
            "error": error,
            "total_latency_ms": latency,
            "retrieval_metadata": metadata,
            "retrieval_context": question_retrieval(trace, answer_mode=metadata.get("answer_mode")),
            "retrieved_sessions": retrieved,
            "delivered_sessions": delivered,
            "retrieval_metrics": recall(
                retrieved, raw["answer_session_ids"], exact=exact, abstention=history.abstention
            ),
            "delivery_metrics": recall(
                delivered,
                raw["answer_session_ids"],
                exact=packed_exact,
                abstention=history.abstention,
            ),
            "delivered_turn_ids_lower_bound": list(dict.fromkeys(turns)),
            "turn_delivery_metrics": recall(
                turns, gold_turns, exact=False, abstention=history.abstention
            ),
            "usage": summarize_usage(trace.calls),
            "context_tokens": context_tokens(trace.events, trace.calls),
            "final_answer_context_tokens": final_context,
            "comparison_diagnostics": comparison[2] if comparison else None,
            "state_verified": True,
        }
        trace.emit("semantic_fingerprint", before=before, after=after, verified=True)
        archive = append_trace(directory, trace)
        row.update(
            trace_archive=archive["trace_archive"],
            trace_archive_sha256=archive["trace_archive_sha256"],
        )
        append(directory / "result_rows.jsonl", row)
        append(
            directory / "evaluation_attempts.jsonl",
            {
                "evaluation_id": key,
                "trace_id": trace.identity,
                "state": "FINISHED",
                "status": row["status"],
            },
        )
        atomic(
            directory / "verified_blocks" / f"{history.id}-{method}.json",
            {"status": "VERIFIED", "before": before, "after": after, "evaluation_id": key},
        )
        done.add(key)
        progress.update(
            phase="evaluation",
            completed=len(done),
            expected=manifest["expected_evaluations"],
            current_question=raw["question_id"],
            method=method,
        )
