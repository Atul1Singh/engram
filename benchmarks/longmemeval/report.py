"""Offline reports from immutable results, SDK journals and verified archives."""

from __future__ import annotations

import html
import json
from collections import Counter, defaultdict
from pathlib import Path

from benchmarks.lifecycle.ledger import atomic, digest, expand_trace, iter_read, read, usage_record
from benchmarks.lifecycle.metrics import quantile
from benchmarks.lifecycle.observer import summarize_usage
from benchmarks.lifecycle.report import csv_write

from . import SCORE_LABEL, evaluation_methods
from .analysis import analysis_body, question_csv, summarize
from .audit import question_body, question_detail
from .dataset import Dataset
from .metrics import bootstrap


def _page(title, body):
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title><style>body{{font:16px system-ui;max-width:1200px;margin:2rem auto;padding:1rem}}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6fa;padding:1rem}"
        "td,th{padding:.5rem;border:1px solid #ccc}table{border-collapse:collapse}a{color:#1658b7}"
        "details{margin:1rem 0}summary{cursor:pointer;color:#1658b7}h2{margin-top:2rem}</style>"
        f"<h1>{html.escape(title)}</h1>{body}</html>"
    )


def _pre(value):
    return "<pre>" + html.escape(json.dumps(value, ensure_ascii=False, indent=2)) + "</pre>"


def write_analysis(directory, analysis):
    atomic(directory / "metrics.json", analysis)
    nav = '<nav><a href="summary.html">Benchmark summary</a> · <a href="metrics.csv">Question metrics CSV</a> · <a href="metrics.json">Complete metrics JSON</a></nav>'
    for name, content in (
        ("metrics.csv", question_csv(analysis)),
        ("metrics.html", _page("LongMemEval metrics", nav + analysis_body(analysis))),
    ):
        target = directory / name
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(target)


def generate(directory, *, provisional=False):
    directory = Path(directory)
    manifest = json.loads((directory / "run_manifest.json").read_text())
    dataset = Dataset(directory / "dataset")
    if (
        dataset.manifest.get("parent_index_sha256", dataset.manifest["index_sha256"])
        != manifest["dataset_index_sha256"]
    ):
        raise ValueError("Report dataset differs from run manifest")
    methods = evaluation_methods(manifest.get("profile"))
    score_label = manifest.get("judge", {}).get("label", SCORE_LABEL)
    expected = {f"{identity}:{method}" for identity in manifest["selected_ids"] for method in methods}
    rows = read(directory / "result_rows.jsonl")
    scores = read(directory / "scores.jsonl")
    analysis = summarize(rows, scores, [dataset.by_id[identity] for identity in manifest["selected_ids"]])
    score_map = {row["question_id"]: row for row in scores}
    identifiers = [row["evaluation_id"] for row in rows]
    errors = []
    if len(identifiers) != len(set(identifiers)) or set(identifiers) - expected:
        errors.append("DUPLICATE_OR_UNEXPECTED_EVALUATIONS")
    if len(score_map) != len(scores):
        errors.append("DUPLICATE_SCORES")
    native = [row for row in rows if row["method"] == "native"]
    if set(score_map) - {r["question_id"] for r in native if r["status"] == "COMPLETE"}:
        errors.append("UNEXPECTED_SCORES")
    terminal, started, terminal_count = {}, set(), 0
    for path in directory.glob("provider_attempts.*.jsonl"):
        for row in iter_read(path):
            if row["state"] == "STARTED":
                started.add(row["attempt_id"])
            elif row["state"] == "FINISHED":
                terminal_count += 1
                terminal[row["attempt_id"]] = {
                    **{
                        key: value
                        for key, value in usage_record(row).items()
                        if key not in {"request", "response_text"}
                    },
                    "request_sha256": digest(row.get("request")),
                    "response_sha256": digest(row.get("response_text")),
                    "journal": path.name,
                }
    if len(terminal) != terminal_count:
        errors.append("DUPLICATE_PROVIDER_TERMINALS")
    if started - set(terminal):
        errors.append("UNFINISHED_PROVIDER_ATTEMPTS")
    if set(terminal) - started:
        errors.append("PROVIDER_TERMINAL_WITHOUT_START")
    archived_attempts = {}
    for index in iter_read(directory / "trace.jsonl"):
        trace = expand_trace(directory, index)
        for call in trace.get("calls", []):
            archived_attempts[call["attempt_id"]] = {
                key: call.get(key) for key in ("input_tokens", "output_tokens", "status")
            }
    for identity, call in archived_attempts.items():
        journal = terminal.get(identity)
        if journal is None or any(
            call.get(key) != journal.get(key) for key in ("input_tokens", "output_tokens", "status")
        ):
            errors.append("PROVIDER_ACCOUNTING_MISMATCH")
            break
    # Interrupted submissions may have no completed trace. They remain in lifecycle totals.
    attempts = list(terminal.values())
    attempts_by_trace = defaultdict(list)
    attempts_by_evaluation = defaultdict(list)
    for call in attempts:
        attempts_by_trace[call.get("trace_id")].append(call)
        if call.get("component") == "query":
            attempts_by_evaluation[call.get("evaluation_id")].append(call)
    for row in rows:
        current_usage = summarize_usage(attempts_by_trace[row["trace_id"]])
        if any(
            current_usage.get(key) != row["usage"].get(key)
            for key in ("known_total_tokens", "unknown_usage_calls")
        ):
            errors.append("QUESTION_ACCOUNTING_MISMATCH")
        row["usage_all_attempts"] = summarize_usage(attempts_by_evaluation[row["evaluation_id"]])
    usage = {
        component: summarize_usage([c for c in attempts if c.get("component") == component])
        for component in ("ingestion", "query", "judge", "provider_preflight")
    }
    if set(identifiers) != expected:
        errors.append("MISSING_EVALUATIONS")
    for row in rows:
        proof_path = (
            directory / "verified_blocks" / f"{row['conversation_id']}-{row['method']}.json"
        )
        if (
            not proof_path.exists()
            or json.loads(proof_path.read_text()).get("status") != "VERIFIED"
        ):
            errors.append("MISSING_STATE_PROOF")
        elif (proof := json.loads(proof_path.read_text()))["before"] != proof["after"]:
            errors.append("INVALID_STATE_PROOF")
        if (
            row["status"] == "COMPLETE"
            and row["method"] == "native"
            and row["question_id"] not in score_map
        ):
            errors.append("MISSING_JUDGE_SCORE")
        expand_trace(directory, row)
        if row["method"] == "native" and row["context_tokens"].get("context_unavailable_attempts"):
            errors.append("MISSING_CONTEXT_MEASUREMENTS")
    if (
        not (directory / "validation.json").exists()
        or json.loads((directory / "validation.json").read_text()).get("status") != "PASSED"
    ):
        errors.append("MISSING_VALIDATION")
    for name in ("isolation_manifest.json", "stack_verified.json", "provider_preflight.json"):
        if not (directory / name).exists():
            errors.append("MISSING_RUNTIME_PROOF")
    if (directory / "state_mutation.json").exists():
        errors.append("STATE_MUTATION")
    groups = defaultdict(list)
    categories = defaultdict(list)
    values = []
    for identity in manifest["selected_ids"]:
        item = dataset.by_id[identity]
        value = int(bool(score_map.get(item["question_id"], {}).get("label")))
        groups[item["group"]].append(value)
        categories[dataset.get(identity).raw["question_type"]].append(value)
        values.append(value)
    accuracy = sum(values) / len(values) if values else None
    non_abs = [value for key, group in groups.items() if key != "abstention" for value in group]
    comparisons = {}
    for method in methods:
        subset = [
            r
            for r in rows
            if r["method"] == method and not r["abstention"] and r["status"] == "COMPLETE"
        ]
        comparisons[method] = {"eligible": len(subset), "metrics": {}}
        for stage, field in (("retrieved", "retrieval_metrics"), ("delivered", "delivery_metrics")):
            metrics = comparisons[method]["metrics"][stage] = {}
            for name in ("any_hit", "all_hit", "fraction_recalled"):
                available = [r[field][name] for r in subset if name in r[field]]
                metrics[name] = sum(available) / len(available) if available else None
            metrics["statuses"] = dict(Counter(r[field]["status"] for r in subset))
            for k in (5, 10, 20):
                available = [
                    r[field][f"at_{k}"] for r in subset if r[field].get(f"at_{k}") is not None
                ]
                metrics[f"at_{k}"] = (
                    {
                        name: sum(m[name] for m in available) / len(available)
                        for name in (
                            "any_hit",
                            "all_hit",
                            "fraction_recalled",
                            "precision",
                            "mrr",
                            "ndcg",
                        )
                    }
                    if available
                    else None
                )
    failed = sum(r["status"] != "COMPLETE" for r in rows)
    status = "INCOMPLETE" if errors else "COMPLETE_WITH_ERRORS" if failed else "COMPLETE"
    summary = {
        "benchmark": "LongMemEval_S cleaned",
        "score_label": score_label,
        "repair_lineage": manifest.get("repair_lineage"),
        "status": "PROVISIONAL" if provisional else status,
        "completion_status": status,
        "expected_questions": len(values),
        "expected_evaluations": len(expected),
        "executed": len(rows),
        "failed_evaluations": failed,
        "judged_questions": len(score_map),
        "accuracy": accuracy if not errors else None,
        "observed_judged_accuracy": sum(bool(row.get("label")) for row in scores) / len(scores) if scores else None,
        "accuracy_status": "PROVISIONAL" if errors else "FINAL",
        "accuracy_ci95": bootstrap(values, 200 if provisional else 2000) if not errors else None,
        "category_accuracy": {key: sum(group) / len(group) for key, group in categories.items()},
        "sampling_group_accuracy": {key: sum(group) / len(group) for key, group in groups.items()},
        "macro_accuracy": sum(sum(group) / len(group) for group in categories.values())
        / len(categories)
        if categories
        else None,
        "non_abstention_accuracy": sum(non_abs) / len(non_abs) if non_abs else None,
        "abstention_accuracy": sum(groups["abstention"]) / len(groups["abstention"])
        if groups["abstention"]
        else None,
        "accounting": "MISMATCH"
        if any(
            "ACCOUNTING" in error
            or error
            in {
                "DUPLICATE_PROVIDER_TERMINALS",
                "PROVIDER_TERMINAL_WITHOUT_START",
                "UNFINISHED_PROVIDER_ATTEMPTS",
            }
            for error in errors
        )
        else "RECONCILED",
        "usage": usage,
        "query_latency_ms": {
            f"p{p}": quantile([r.get("total_latency_ms") for r in native], p / 100)
            for p in (50, 95, 99)
        },
        "comparisons": comparisons,
        "issues": sorted(set(errors)),
        "dataset_diagnostics": manifest.get("dataset_diagnostics", {}),
        "limitations": [
            *( ["Repair continuation reuses committed canonical state. Expired inherited workflow timings are unavailable; fresh repair workflows retain exact Temporal verification."] if manifest.get("repair_lineage") else []),
            *(["Configured Frontier judge differs from official GPT-4o scoring."] if score_label == SCORE_LABEL else []),
            "Native staged retrieval is not a globally ranked session list; ranked native metrics are unavailable.",
            "Delivered evidence uses observed source-text matches and is a lower bound.",
            "Paired-event evidence establishes session attribution, not exact turn attribution.",
            "Local context token counts are separate from provider billing.",
        ],
    }
    atomic(directory / "summary.json", summary)
    atomic(
        directory / "accounting.json",
        {
            "status": summary["accounting"],
            "terminal_attempts": len(terminal),
            "archived_attempts": len(archived_attempts),
            "unarchived_attempts": sorted(set(terminal) - set(archived_attempts)),
            "usage": usage,
        },
    )
    csv_write(directory / "model_calls.csv", attempts)
    csv_write(
        directory / "token_attempts.csv",
        [c for c in attempts if c.get("provider_role") == "frontier"],
    )
    csv_write(directory / "technical.csv", rows)
    management, index_links = [], []
    details = directory / "questions"
    details.mkdir(exist_ok=True)
    for row in native:
        history = dataset.get(row["conversation_id"])
        score = score_map.get(row["question_id"])
        related = [r for r in rows if r["conversation_id"] == history.id]
        detail = question_detail(directory, history.id, results=related, scores=scores)
        name = history.id
        atomic(details / f"{name}.json", detail)
        (details / f"{name}.html").write_text(
            _page(row["question"], question_body(detail, json_link=f"{name}.json")), encoding="utf-8"
        )
        link = f"questions/{name}.html"
        management.append(
            {
                "Question ID": row["question_id"],
                "Category": row["question_type"],
                "Question": row["question"],
                "Question Date": row["question_date"],
                "Expected Answer / Rubric": row["gold_answer"],
                "Engram Answer": row["prediction"],
                "Retrieved Data / Frontier Context": row.get("retrieval_context"),
                "Custom Judge Correct": score["label"] if score else None,
                "Answer Metrics": detail["metrics"]["answer"],
                "Retrieved Sessions": row["retrieved_sessions"],
                "Delivered Sessions": row["delivered_sessions"],
                "Retrieval Metrics": row["retrieval_metrics"],
                "Delivery Metrics": row["delivery_metrics"],
                "Query Usage": row["usage_all_attempts"],
                "Context Tokens (Local)": row["context_tokens"],
                "Final Answer Context Tokens (Local)": row.get("final_answer_context_tokens"),
                "Judge Usage": score["usage"] if score else None,
                "Response Seconds": (row["total_latency_ms"] or 0) / 1000,
                "Status": row["status"],
                "Issue": row["error"],
                "Detail Page": link,
            }
        )
        index_links.append(
            f'<li><a href="{link}">{html.escape(row["question_id"] + ": " + row["question"])}</a></li>'
        )
    csv_write(directory / "management.csv", management)
    csv_write(
        directory / "management_compact.csv",
        [
            {
                key: value[:1000] + "…" if isinstance(value, str) and len(value) > 1000 else value
                for key, value in row.items()
            }
            for row in management
        ],
    )
    search = '<input id="search" placeholder="Search questions" oninput="for(const li of document.querySelectorAll(\'li\'))li.hidden=!li.textContent.toLowerCase().includes(this.value.toLowerCase())">'
    (directory / "question_report.html").write_text(
        _page("LongMemEval questions", search + "<ul>" + "".join(index_links) + "</ul>")
    )
    (directory / "summary.html").write_text(
        _page(
            "LongMemEval_S benchmark",
            '<a href="question_report.html">Question reports</a> · <a href="metrics.html">Evaluation metrics</a>' + _pre(summary),
        )
    )
    (directory / "summary.md").write_text(
        f"# LongMemEval_S benchmark\n\n{score_label}\n\nStatus: {summary['status']}\n\nAccuracy: {summary['accuracy']}\n\n"
        "[Question reports](question_report.html) · [Management CSV](management.csv) · [Full summary](summary.json)\n"
    )
    atomic(directory / "retrieval_comparisons.json", comparisons)
    write_analysis(directory, analysis)
    return summary
