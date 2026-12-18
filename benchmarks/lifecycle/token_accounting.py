"""Local source/context counts from lossless reads and actual SDK request bodies.

These counts describe text, never allocate provider billing. Matching source text
establishes a lower bound on delivery, not semantic support or answer attribution.
"""
from __future__ import annotations

import json
from collections import defaultdict

from engram.tokens import ENCODING_NAME, count_tokens_exact

from .ledger import digest, safe

POLICY = "database-frontier-tokens-v1"
STORES = {"postgres_conversations": "postgresql", "postgres_canonical": "postgresql",
          "neo4j": "neo4j", "redis_sessions": "redis"}
TEXT_FIELDS = {"text", "content", "body", "abstract", "summary", "compacted",
               "l0_abstract", "l1_summary", "key_facts", "object_value", "canonical_name",
               "subject_name", "object_entity_name", "predicate", "blip_caption",
               "caption", "description", "overview"}
ID_FIELDS = {"id", "event_id", "source_event_id", "claim_id", "memory_id", "version_id",
             "session_id", "turn_idx"}
SUMMARY_COLUMNS = ["database_returned_tokens", "database_distinct_content_tokens",
                   "submitted_context_tokens", "submitted_retrieved_context_tokens",
                   "submitted_source_text_tokens_lower_bound", "frontier_submission_count",
                   "context_unavailable_attempts"]
ATTEMPT_COLUMNS = ["evaluation_id", "qa_id", "trace_id", "attempt_id", "operation_id",
                   "model", "phase", "status", "submission", "produced_final_answer",
                   "context_status", "submitted_context_tokens", "submitted_retrieved_context_tokens",
                   "retrieved_context_status", "submitted_source_text_tokens_lower_bound",
                   "system_text_tokens", "question_text_tokens", "serialized_request_tokens",
                   "database_returned_tokens", "database_distinct_content_tokens",
                   "provider_input_tokens", "provider_output_tokens", "context_sha256",
                   "request_sha256", "policy", "tokenizer", "count_source", "database_scope_status", "measurement_latency_ms", "detail_json"]


def _json(value):
    return json.dumps(safe(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _fragments(value, path=(), identities=None):
    """Unbounded text-field projection; arrays are never report-preview arrays."""
    identities = identities or {}
    if isinstance(value, dict):
        identities = {**identities, **{k: v for k, v in value.items() if k in ID_FIELDS}}
        for key, part in value.items():
            if key in TEXT_FIELDS and part is not None:
                text = part if isinstance(part, str) else _json(part)
                if text:
                    yield {"path": [*path, key], "text": text, "source_ids": identities}
            elif isinstance(part, (list, dict)) and key not in {"embedding", "embeddings", "vector", "vectors"}:
                yield from _fragments(part, (*path, key), identities)
    elif isinstance(value, list):
        for index, part in enumerate(value):
            yield from _fragments(part, (*path, index), identities)


def database_reads(events):
    """Repeated reads count repeatedly; distinct content deduplicates by store."""
    reads, fragments = [], []
    totals = {store: {"returned_tokens": 0, "distinct_content_tokens": 0,
                      "successful_reads": 0, "failed_reads": 0} for store in set(STORES.values())}
    distinct = defaultdict(set)
    for index, event in enumerate(events):
        store = STORES.get(event.get("store"))
        if event.get("kind") != "store" or store is None:
            continue
        if "result" not in event:
            totals[store]["failed_reads"] += 1
            reads.append({"event_index": index, "store": store, "operation": event.get("function"),
                          "status": "FAILED", "returned_tokens": None})
            continue
        parts = list(_fragments(event["result"]))
        count = 0
        for fragment in parts:
            text = fragment["text"]
            size = count_tokens_exact(text)
            count += size
            hashed = digest(text)
            if hashed not in distinct[store]:
                totals[store]["distinct_content_tokens"] += size
                distinct[store].add(hashed)
            fragments.append({**fragment, "event_index": index, "store": store,
                              "text_sha256": hashed})
        totals[store]["returned_tokens"] += count
        totals[store]["successful_reads"] += 1
        reads.append({"event_index": index, "store": store, "operation": event.get("function"),
                      "status": "MEASURED" if parts else "NO_SOURCE_TEXT_FIELDS",
                      "returned_tokens": count, "fragment_count": len(parts),
                      "result_sha256": digest(event["result"])})
    return {"policy": POLICY, "tokenizer": ENCODING_NAME, "count_source": "local_tokenizer",
            "database_returned_tokens": sum(t["returned_tokens"] for t in totals.values()),
            "database_distinct_content_tokens": sum(t["distinct_content_tokens"] for t in totals.values()),
            "by_store": totals, "reads": reads}, fragments


def _texts(request):
    """Only actual textual SDK inputs; arbitrary request fields are not context."""
    result = []
    if isinstance(request.get("instructions"), str):
        result.append(("system", request["instructions"]))
    def content(role, value):
        if isinstance(value, str):
            result.append((role, value))
        elif isinstance(value, list):
            for part in value:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    result.append((role, part["text"]))
    for name in ("input", "messages"):
        value = request.get(name)
        if isinstance(value, str):
            content("user", value)
        elif isinstance(value, list):
            for message in value:
                if isinstance(message, dict):
                    content(message.get("role", "user"), message.get("content"))
    return result


def _json_fields(text):
    """Offsets into the original JSON, retaining whitespace and string escapes."""
    decoder = json.JSONDecoder()
    fields = {}
    position = len(text) - len(text.lstrip())
    if not text[position:].startswith("{"):
        return fields
    position += 1
    try:
        while True:
            while text[position].isspace():
                position += 1
            if text[position] == "}":
                return fields
            key, position = decoder.raw_decode(text, position)
            if not isinstance(key, str) or key in fields:
                return {}
            while text[position].isspace():
                position += 1
            if text[position] != ":":
                return {}
            position += 1
            while text[position].isspace():
                position += 1
            start = position
            value, position = decoder.raw_decode(text, position)
            fields[key] = (start, position, value)
            while text[position].isspace():
                position += 1
            if text[position] == "}":
                return fields
            if text[position] != ",":
                return {}
            position += 1
    except (IndexError, ValueError):
        return {}


def _context(texts, expected=None, method=None):
    for role, text in texts:
        if role in {"system", "developer"}:
            continue
        if expected is not None:
            prefix = "<msc>\n" + expected + "\n</msc>\n\n<user_query>\n"
            if text.startswith(prefix) and text.endswith("\n</user_query>"):
                return expected, text[len(prefix):-len("\n</user_query>")], "SDK_REQUEST"
        # rpartition tolerates literal closing tags inside untrusted source text.
        head, marker, tail = text.rpartition("\n</msc>\n\n<user_query>\n")
        if marker and head.startswith("<msc>\n") and tail.endswith("\n</user_query>"):
            return head[len("<msc>\n"):], tail[:-len("\n</user_query>")], "SDK_REQUEST"
        if expected is not None and text == expected:
            return text, None, "SDK_REQUEST"
        if method == "plan_retrieval":
            fields = _json_fields(text)
            if {"query", "conversation_excerpt", "verified_evidence"}.issubset(fields):
                return text, fields["query"][2], "SDK_REQUEST_PLANNING_JSON"
    return None, None, "UNAVAILABLE_REQUEST_CONTEXT_FORMAT"


def _retrieved_regions(context):
    """Recognize native evidence envelopes and ContextBuilder source sections."""
    if not context:
        return [], "EMPTY_CONTEXT"
    fields = _json_fields(context)
    if {"conversation_excerpt", "verified_evidence"}.issubset(fields):
        return [(a, b) for key in ("conversation_excerpt", "verified_evidence")
                for a, b, value in [fields[key]] if value], "NATIVE_PLANNING_SOURCE_FIELDS"
    try:
        value, end = json.JSONDecoder().raw_decode(context)
        if isinstance(value, list) and all(isinstance(item, dict) and "source_kind" in item for item in value):
            return [(0, end)] if value else [], "NATIVE_EVIDENCE_ENVELOPE"
    except ValueError:
        pass
    headings = ("## Session context (not canonical memory)\n", "## Verified canonical memory\n")
    boundaries = (*headings, "## Retrieval assessment\n", "## User query\n")
    if any(context.count(heading) > 1 for heading in boundaries):
        return [], "UNAVAILABLE_FORMAT"
    regions = []
    for heading in headings:
        start = context.find(heading)
        if start < 0:
            continue
        start += len(heading)
        ends = [position for boundary in boundaries
                if (position := context.find("\n\n" + boundary, start)) >= 0]
        end = min(ends, default=len(context))
        if context[start:end].strip() not in {"", "(none)"}:
            regions.append((start, end))
    return regions, "NATIVE_SOURCE_SECTIONS" if any(h in context for h in headings) else "UNAVAILABLE_FORMAT"


def _union(spans):
    merged = []
    for start, end in sorted(set(spans)):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def measure_submission(request, events, *, expected_context=None, method=None):
    """Measure at the SDK boundary, using only database reads already observed."""
    db, fragments = database_reads(events)
    texts = _texts(request)
    context, question, status = _context(texts, expected_context, method)
    measurement = {"policy": POLICY, "tokenizer": ENCODING_NAME,
                   "observed_event_count": len(events), "database_scope_status": "READS_BEFORE_SUBMISSION",
                   "count_source": "local_tokenizer_not_provider_billing", "context_status": status,
                   "request_sha256": digest(request), "serialized_request_tokens": count_tokens_exact(_json(request)),
                   "system_text_tokens": sum(count_tokens_exact(t) for role, t in texts if role in {"system", "developer"}),
                   "question_text_tokens": count_tokens_exact(question) if question is not None else None,
                   "database_returned_tokens": db["database_returned_tokens"],
                   "database_distinct_content_tokens": db["database_distinct_content_tokens"],
                   "database_by_store": db["by_store"], "context_sha256": None,
                   "submitted_context_tokens": None, "submitted_retrieved_context_tokens": None,
                   "submitted_source_text_tokens_lower_bound": None, "source_matches": [],
                   "retrieved_context_status": "UNAVAILABLE", "mapping_status": "UNAVAILABLE"}
    if context is None:
        return measurement
    measurement.update(context_sha256=digest(context), submitted_context_tokens=count_tokens_exact(context),
                       prepared_context_matches=expected_context == context if expected_context is not None else None)
    regions, region_status = _retrieved_regions(context)
    measurement["retrieved_context_status"] = region_status
    if region_status != "UNAVAILABLE_FORMAT":
        measurement["submitted_retrieved_context_tokens"] = sum(count_tokens_exact(context[a:b]) for a, b in regions)
    # Unknown context layouts cannot safely distinguish a question from source.
    matches, spans = [], []
    for fragment in fragments if regions else []:
        variants = {fragment["text"], json.dumps(fragment["text"], ensure_ascii=False)[1:-1],
                    json.dumps(fragment["text"], ensure_ascii=True)[1:-1]}
        found = []
        for start, end in regions:
            for variant in variants:
                position = start
                while variant and (position := context.find(variant, position, end)) >= 0:
                    found.append((position, position + len(variant)))
                    position += len(variant)
        if found:
            spans.extend(found)
            matches.append({k: v for k, v in fragment.items() if k != "text"} | {"context_spans": _union(found)})
    measurement.update(source_matches=matches, mapping_status="EXACT_TEXT_MATCH_LOWER_BOUND",
                       submitted_source_text_tokens_lower_bound=sum(count_tokens_exact(context[a:b]) for a, b in _union(spans)) if regions else 0 if region_status != "UNAVAILABLE_FORMAT" else None)
    return measurement


def summarize(events, calls):
    db, _ = database_reads(events)
    db.pop("reads")  # Per-read evidence stays in the lossless trace, not CSV previews.
    frontier = [c for c in calls if c.get("provider_role") == "frontier"]
    measurements = [c.get("context_measurement") for c in frontier]
    result = {**db, "frontier_submission_count": len(frontier),
              "context_unavailable_attempts": sum(not m or m.get("submitted_context_tokens") is None for m in measurements)}
    for field in ("submitted_context_tokens", "submitted_retrieved_context_tokens", "submitted_source_text_tokens_lower_bound"):
        values = [m.get(field) if m else None for m in measurements]
        result[field] = sum(values) if all(v is not None for v in values) else None
    return result
