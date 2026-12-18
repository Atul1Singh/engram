"""Readable, lossless question inspection shared by live and offline reports."""

from __future__ import annotations

import gzip
import html
import json
from pathlib import Path

from benchmarks.lifecycle.ledger import expand_trace, iter_read
from benchmarks.lifecycle.token_accounting import database_reads

from .analysis import ANSWER_FIELDS, question_metrics, table
from .dataset import Dataset


def records(path):
    return list(iter_read(path, live=True))


def question_detail(directory, identity, *, results=None, scores=None):
    directory = Path(directory)
    history = Dataset(directory / "dataset").get(identity)
    if results is None:
        results = records(directory / "result_rows.jsonl")
    if scores is None:
        scores = records(directory / "scores.jsonl")
    related = [r for r in results if r["conversation_id"] == identity]
    native = next((r for r in related if r["method"] == "native"), None)
    score = next((r for r in scores if r["question_id"] == history.raw["question_id"]), None)
    checkpoint = directory / "checkpoints" / identity / "completed.json.gz"
    memory = {}
    if checkpoint.exists():
        with gzip.open(checkpoint, "rt") as stream:
            snapshot = json.load(stream)
        memory = {name: snapshot["postgres"].get(name, []) for name in (
            "memory_nodes", "memory_versions", "memory_claims", "memory_evidence", "ingest_artifacts")}
    variants = [{"result": r, "trace": expand_trace(directory, r)} for r in related]
    native_trace = next((v["trace"] for v in variants if v["result"]["method"] == "native"), None)
    return {
        "result": native,
        "score": score,
        "source_history": history.raw,
        "ingested_memory": memory,
        "source_provenance": records(directory / "provenance" / f"{identity}.jsonl"),
        "variants": variants,
        "judge_trace": expand_trace(directory, score) if score else None,
        "metrics": question_metrics(native, score),
        "database_token_reads": database_reads(native_trace["events"])[0] if native_trace else None,
    }


def pre(value):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    return "<pre>" + html.escape(text) + "</pre>"


def fold(title, value, *, opened=False):
    return f'<details{" open" if opened else ""}><summary>{html.escape(title)}</summary>{pre(value)}</details>'


def question_body(detail, *, json_link=None):
    source, result = detail["source_history"], detail.get("result") or {}
    score = detail.get("score")
    native = next((v["trace"] for v in detail["variants"] if v["result"]["method"] == "native"), {})
    events, calls = native.get("events", []), native.get("calls", [])
    metrics = detail.get("metrics") or question_metrics(result, score)
    verdict = {True: "Correct", False: "Incorrect", None: "Pending"}[metrics["judge"]]
    body = '<nav><a href="../">Live run</a> · <a href="../question_report.html">Question index</a></nav>'
    body += f'<p><strong>{html.escape(source["question_id"])} · {html.escape(source["question_type"])} · {verdict}</strong></p>'
    body += "<h2>Question</h2>" + pre(source["question"])
    body += "<h2>Reference answer / rubric</h2>" + pre(source["answer"])
    body += "<p>The benchmark uses the reference and evidence labels only during evaluation.</p>"
    body += "<h2>Engram response</h2>" + pre(result.get("prediction") if result.get("prediction") is not None else "Awaiting ingestion and evaluation")
    body += "<h2>Answer and retrieval metrics</h2>"
    body += "<p>" + html.escape(metrics["diagnostic"]) + "</p>"
    if metrics["answer"]["status"] == "MEASURED":
        body += table(
            ("Exact match", "Token precision", "Token recall", "Token F1", "ROUGE-L F1"),
            [[f'{metrics["answer"][field]:.3f}' for field in ANSWER_FIELDS]],
        )
    body += fold("Metric calculation, evidence coverage and timing", metrics)
    body += '<p><a href="../metrics.html">Metric definitions and aggregate results</a></p>'
    body += fold("Answer mode, query timing, evidence coverage and errors", result)
    tokens = metrics.get("text_tokens") or {}
    if tokens:
        body += "<h2>Token flow for this question</h2>"
        body += "<p>Local text counts use " + html.escape(str(tokens.get("tokenizer", "the run tokenizer"))) + ". Provider usage appears with each model call.</p>"
        body += table(
            ("Measurement", "Tokens"),
            [(label, value if value is not None else "Unavailable") for label, value in (
                ("Database text returned across all reads", tokens.get("database_returned_tokens")),
                ("Distinct returned text per store", tokens.get("database_distinct_content_tokens")),
                ("Context submitted across frontier attempts", tokens.get("submitted_context_tokens")),
                ("Retrieved context submitted across frontier attempts", tokens.get("submitted_retrieved_context_tokens")),
                ("Verbatim source text matched in context (lower bound)", tokens.get("submitted_source_text_tokens_lower_bound")),
                ("Context used for the final answer", metrics.get("final_answer_context_tokens")),
            )],
        )
        body += fold("Store totals and per-read token counts", detail.get("database_token_reads"))
    body += "<h2>1. Data fetched from stores</h2><p>These are complete recorded store results. Retrieval may filter or pack them before a model call.</p>"
    counts = {r["event_index"]: r for r in (detail.get("database_token_reads") or {}).get("reads", [])}
    for i, event in enumerate(events):
        if event.get("kind") != "store":
            continue
        count = counts.get(i, {}).get("returned_tokens")
        label = f'{event.get("store")} / {event.get("function")} / {event.get("stage")}'
        if count is not None:
            label += f" · {count:,} returned text tokens"
        body += fold(label, event)
    if not any(e.get("kind") == "store" for e in events):
        body += "<p>No store reads recorded yet.</p>"
    body += "<h2>2. Context passed to answer calls</h2><p>Each block is the exact recorded memory context for that call. The SDK requests below show what was submitted, including prompts and any retries.</p>"
    contexts = [e for e in events if e.get("kind") == "model_context"]
    body += "".join(fold(f'{i}. {e.get("phase")} / {e.get("stage")} / {e.get("operation_id")}', e.get("text", ""), opened=True) for i, e in enumerate(contexts, 1)) or "<p>No answer-model context recorded yet. A deterministic answer may require no answer-model call; check the answer mode.</p>"
    body += "<h2>3. Exact model requests and returned text</h2><p>Transport credentials are excluded. Requests and returned text are retained without preview truncation. Input, output and reasoning token measurements accompany each attempt.</p>"
    for i, call in enumerate(calls, 1):
        body += f'<h3>Call {i} · {html.escape(str(call.get("phase")))} · {html.escape(str(call.get("provider_role")))} · {html.escape(str(call.get("status")))}</h3>'
        measured = call.get("context_measurement") or {}
        body += table(
            ("Submitted context", "Retrieved context", "Provider input", "Provider output"),
            [[value if value is not None else "—" for value in (
                measured.get("submitted_context_tokens"),
                measured.get("submitted_retrieved_context_tokens"),
                call.get("provider_input_tokens"),
                call.get("provider_output_tokens"),
            )]],
        )
        body += fold("Exact SDK request", call.get("request"), opened=True)
        body += fold("Returned response text", call.get("response_text"), opened=True)
        body += fold("Complete attempt, token usage and context measurements", call)
    if not calls:
        body += "<p>No SDK attempts in the native query yet.</p>"
    body += "<h2>4. Judge verdict and request</h2>" + fold("Judge result", score, opened=True)
    body += fold("Full judge trace, including request and response", detail.get("judge_trace"))
    body += "<h2>5. Retrieval comparisons</h2><p>BM25, vector, hybrid, graph and hybrid plus graph perform retrieval only. They do not generate comparison answers.</p>"
    for variant in detail["variants"]:
        if variant["result"]["method"] != "native":
            body += fold(variant["result"]["method"], variant)
    body += "<h2>6. Original history and ingested memory</h2>"
    body += fold("Complete original source history, including evaluation-only labels", source)
    body += fold("Canonical memory, claims, versions and evidence at the final checkpoint", detail["ingested_memory"])
    body += fold("Original message to accepted event provenance", detail["source_provenance"])
    body += "<h2>7. Full native timeline</h2>" + fold("Every recorded tool, store, routing and model event", native)
    if json_link:
        body += f'<p><a href="{html.escape(json_link, quote=True)}">Download full question JSON</a></p>'
    return body
