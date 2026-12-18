"""Supplemental diagnostics computed from recorded results without model calls."""

from __future__ import annotations

import csv
import html
import io
import re
import unicodedata
from collections import Counter

from benchmarks.lifecycle.metrics import quantile

from . import METHODS


POLICY = "longmemeval-diagnostics-v1"
DEFINITIONS = {
    "judge_accuracy": "Correct verdicts divided by recorded verdicts. The main report publishes official accuracy after all expected verdicts and validation are present.",
    "normalized_exact_match": "Equality of word sequences after Unicode NFKC normalization, case folding and extraction of Unicode word runs.",
    "token_precision_recall_f1": "Count overlapping word occurrences using the minimum count for each word. Divide the overlap by prediction words for precision and by reference words for recall. F1 = 2 × precision × recall / (precision + recall). No overlap gives zero.",
    "rouge_l_f1": "Use the longest common subsequence in place of word overlap, then compute the same harmonic mean.",
    "answer_metric_scope": "Text metrics summarize successful native answers with a nonempty reference. Abstention uses its judge rubric. Text overlap measures wording and can disagree with semantic correctness.",
    "retrieval": "Evidence coverage uses annotated answer sessions. Hit means at least one annotated session. Complete coverage means all annotated sessions. Recall is the fraction found. Ranked precision@k uses k slots, MRR@k is the reciprocal rank of the first hit, and nDCG@k discounts hits by log2(rank + 1) and divides by the ideal gain. Retrieval F1@k is the harmonic mean of precision@k and recall@k.",
    "lineage": "Native evidence coverage is a lower bound on verified provenance. Ranked metrics require exact session attribution. A missing traced match can also indicate incomplete provenance.",
    "averaging": "Macro averages weight each eligible question equally. Micro token F1 pools overlap and token counts before scoring. Each table displays measured coverage.",
    "latency": "Query latency percentiles use linear interpolation of successful row timings. Ingestion and judging have their own recorded timings.",
    "tokens": "Store text and submitted context use the run's local tokenizer. Store totals include repeated reads. Distinct counts deduplicate text within a store. Context totals cover frontier submissions, with final-answer context measured separately. Provider usage has its own tokenizer and includes protocol overhead.",
}

ANSWER_FIELDS = ("normalized_exact_match", "token_precision", "token_recall", "token_f1", "rouge_l_f1")
RANK_FIELDS = ("precision", "fraction_recalled", "f1", "mrr", "ndcg", "any_hit", "all_hit")


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def f1(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def overlap_scores(overlap, predicted, reference):
    precision = overlap / predicted if predicted else 0.0
    recall = overlap / reference if reference else 0.0
    return precision, recall, f1(precision, recall)


def lcs(left, right):
    if len(left) < len(right):
        left, right = right, left
    previous = [0] * (len(right) + 1)
    for word in left:
        current = [0]
        for i, other in enumerate(right, 1):
            current.append(previous[i - 1] + 1 if word == other else max(previous[i], current[-1]))
        previous = current
    return previous[-1]


def answer_metrics(result):
    if not result or result.get("status") != "COMPLETE":
        return {"status": "AWAITING_SUCCESSFUL_ANSWER"}
    if result.get("abstention"):
        return {"status": "JUDGE_RUBRIC_ONLY"}
    prediction, gold = result.get("prediction"), result.get("gold_answer")
    if not isinstance(prediction, str) or not isinstance(gold, str) or not (reference := words(gold)):
        return {"status": "MISSING_ANSWER_OR_REFERENCE"}
    predicted = words(prediction)
    overlap = sum((Counter(predicted) & Counter(reference)).values())
    precision, recall, score = overlap_scores(overlap, len(predicted), len(reference))
    subsequence = lcs(predicted, reference)
    return {
        "status": "MEASURED",
        "normalized_exact_match": int(predicted == reference),
        "token_precision": precision,
        "token_recall": recall,
        "token_f1": score,
        "rouge_l_f1": overlap_scores(subsequence, len(predicted), len(reference))[2],
        "word_overlap": overlap,
        "prediction_words": len(predicted),
        "reference_words": len(reference),
        "lcs_words": subsequence,
    }


def retrieval_metrics(measurement):
    if not measurement:
        return {"status": "UNAVAILABLE"}
    return {
        **measurement,
        **{
            name: {**value, "f1": f1(value["precision"], value["fraction_recalled"])}
            for name, value in measurement.items()
            if name.startswith("at_") and value is not None
        },
    }


def diagnostic(result, judge):
    if not result:
        return "Awaiting evaluation"
    if result.get("status") != "COMPLETE":
        return "Query failed"
    if judge is True:
        return "Judge marked correct"
    if judge is None:
        return "Awaiting judge"
    if result.get("abstention"):
        return "Abstention rubric failed"
    retrieved = result.get("retrieval_metrics") or {}
    delivered = result.get("delivery_metrics") or {}
    if retrieved.get("any_hit") is False and delivered.get("any_hit") is False:
        return "No annotated session traced in retrieval or context"
    if retrieved.get("any_hit") and delivered.get("any_hit") is False:
        return "Annotated session traced in retrieval only"
    if delivered.get("all_hit") is True:
        return "All annotated sessions traced in context. Inspect answer and evidence text."
    if delivered.get("any_hit"):
        return "Partial annotated session coverage in context"
    return "Inspect evidence lineage and judge trace"


def means(rows, fields):
    grouped = {field: [r[field] for r in rows if r.get(field) is not None] for field in fields}
    return {field: {"mean": sum(values) / len(values) if values else None, "n": len(values)}
            for field, values in grouped.items()}


def question_metrics(result, score):
    result = result or {}
    judge = score.get("label") if score else None
    return {
        "status": result.get("status", "PENDING"),
        "judge": judge,
        "diagnostic": diagnostic(result, judge),
        "answer": answer_metrics(result),
        "retrieved": retrieval_metrics(result.get("retrieval_metrics")),
        "delivered": retrieval_metrics(result.get("delivery_metrics")),
        "annotated_turn_delivery": result.get("turn_delivery_metrics"),
        "latency_ms": result.get("total_latency_ms"),
        "answer_mode": (result.get("retrieval_metadata") or {}).get("answer_mode"),
        "text_tokens": result.get("context_tokens"),
        "final_answer_context_tokens": result.get("final_answer_context_tokens"),
        "provider_usage": result.get("usage"),
    }


def group_summary(questions):
    verdicts = [q["judge"] for q in questions if q["judge"] is not None]
    answers = [q["answer"] for q in questions if q["answer"]["status"] == "MEASURED"]
    latencies = [q["latency_ms"] for q in questions if q["status"] == "COMPLETE" and q["latency_ms"] is not None]
    return {
        "expected": len(questions),
        "answered": sum(q["status"] == "COMPLETE" for q in questions),
        "query_failures": sum(q["status"] == "FAILED" for q in questions),
        "judged": len(verdicts),
        "correct": sum(verdicts),
        "observed_judge_accuracy": sum(verdicts) / len(verdicts) if verdicts else None,
        "answer_macro": means(answers, ANSWER_FIELDS),
        "answer_micro_f1": overlap_scores(
            *(sum(a[field] for a in answers) for field in ("word_overlap", "prediction_words", "reference_words"))
        )[2] if answers else None,
        "query_latency_ms": {"n": len(latencies), "p50": quantile(latencies, .5), "p95": quantile(latencies, .95)},
    }


def summarize(rows, scores, catalog):
    native = {r["conversation_id"]: r for r in rows if r["method"] == "native"}
    verdicts = {s["question_id"]: s for s in scores}
    questions = [
        {"id": q["id"], "question_id": q["question_id"], "group": q.get("group") or "uncategorized",
         **question_metrics(native.get(q["id"]), verdicts.get(q["question_id"]))}
        for q in catalog
    ]
    methods = {}
    for method in METHODS:
        subset = [r for r in rows if r["method"] == method and r["status"] == "COMPLETE" and not r.get("abstention")]
        stages = {}
        for stage, field in (("retrieved", "retrieval_metrics"), ("delivered", "delivery_metrics")):
            measured = [retrieval_metrics(r.get(field)) for r in subset]
            stages[stage] = {
                "coverage": means(measured, ("any_hit", "all_hit", "fraction_recalled")),
                "statuses": dict(Counter(m["status"] for m in measured)),
                "ranked": {
                    f"at_{k}": means([m[f"at_{k}"] for m in measured if m.get(f"at_{k}") is not None], RANK_FIELDS)
                    for k in (5, 10, 20)
                },
            }
        methods[method] = {"eligible": len(subset), **stages}
    return {
        "policy": POLICY,
        "definitions": DEFINITIONS,
        "overall": group_summary(questions),
        "groups": {group: group_summary([q for q in questions if q["group"] == group])
                   for group in sorted({q["group"] for q in questions})},
        "retrieval_by_method": methods,
        "questions": questions,
    }


def question_csv(analysis):
    output = io.StringIO(newline="")
    token_fields = ("database_returned_tokens", "database_distinct_content_tokens",
                    "submitted_context_tokens", "submitted_retrieved_context_tokens",
                    "submitted_source_text_tokens_lower_bound")
    fields = ("id", "question_id", "group", "status", "judge", "diagnostic", "answer_mode", "latency_ms",
              "final_answer_context_tokens")
    writer = csv.DictWriter(output, fieldnames=(*fields, *ANSWER_FIELDS, *token_fields,
                                              "retrieved_session_recall", "delivered_session_recall"))
    writer.writeheader()
    for q in analysis["questions"]:
        writer.writerow({
            **{field: q[field] for field in fields},
            **{field: q["answer"].get(field) for field in ANSWER_FIELDS},
            **{field: (q["text_tokens"] or {}).get(field) for field in token_fields},
            "retrieved_session_recall": q["retrieved"].get("fraction_recalled"),
            "delivered_session_recall": q["delivered"].get("fraction_recalled"),
        })
    return output.getvalue()


def table(headers, rows):
    head = "".join(f"<th scope='col'>{html.escape(str(value))}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>"
                   for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def metric_text(value, n):
    return "—" if value is None else f"{value:.3f} (n={n})"


def analysis_body(data):
    body = "<h2>Answer quality by question group</h2>"
    body += table(
        ("Group", "Answers", "Judged", "Observed judge accuracy", "Exact match", "Token precision",
         "Token recall", "Token F1", "Micro token F1", "ROUGE-L F1", "Query p50 / p95"),
        [
            (group, f'{summary["answered"]}/{summary["expected"]}', summary["judged"],
             metric_text(summary["observed_judge_accuracy"], summary["judged"]),
             *(metric_text(summary["answer_macro"][field]["mean"], summary["answer_macro"][field]["n"])
               for field in ANSWER_FIELDS[:-1]),
             metric_text(summary["answer_micro_f1"], summary["answer_macro"]["token_f1"]["n"]),
             metric_text(summary["answer_macro"]["rouge_l_f1"]["mean"], summary["answer_macro"]["rouge_l_f1"]["n"]),
             " / ".join(f"{v:.0f} ms" if v is not None else "—" for v in
                        (summary["query_latency_ms"]["p50"], summary["query_latency_ms"]["p95"])))
            for group, summary in (("All", data["overall"]), *data["groups"].items())
        ],
    )
    body += "<h2>Session evidence fetched and delivered</h2>"
    coverage = ("any_hit", "all_hit", "fraction_recalled")
    body += table(
        ("Method", "Stage", "Any hit", "All hit", "Recall", "Lineage"),
        [
            (method, stage, *(metric_text(values["coverage"][f]["mean"], values["coverage"][f]["n"]) for f in coverage),
             ", ".join(f"{status} ({n})" for status, n in values["statuses"].items()) or "Awaiting evaluation")
            for method, stages in data["retrieval_by_method"].items()
            for stage, values in (("retrieved", stages["retrieved"]), ("delivered", stages["delivered"]))
        ],
    )
    body += "<h2>Ranked retrieval metrics</h2>"
    body += table(
        ("Method", "Stage", "Cutoff", "Precision", "Recall", "F1", "MRR", "nDCG", "Hit rate", "All hit"),
        [
            (method, stage, k, *(metric_text(values[field]["mean"], values[field]["n"]) for field in RANK_FIELDS))
            for method, stages in data["retrieval_by_method"].items()
            for stage in ("retrieved", "delivered")
            for k, values in stages[stage]["ranked"].items()
            if values["f1"]["n"]
        ],
    )
    body += "<h2>Metric definitions</h2><dl>" + "".join(
        f"<dt><strong>{html.escape(name.replace('_', ' '))}</strong></dt><dd>{html.escape(definition)}</dd>"
        for name, definition in data["definitions"].items()
    ) + "</dl>"
    return body
