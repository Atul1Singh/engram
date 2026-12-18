import json
from types import SimpleNamespace

import pytest

from benchmarks.lifecycle.observer import Trace, capture, instrument_provider
from benchmarks.lifecycle.token_accounting import database_reads, measure_submission, summarize
from engram.tokens import count_tokens_exact as count


def request(context, question="Where did Alice move?"):
    return {"instructions": "Use evidence only.",
            "input": f"<msc>\n{context}\n</msc>\n\n<user_query>\n{question}\n</user_query>"}


def read(text="Alice moved to Paris.", store="postgres_conversations"):
    return {"kind": "store", "store": store, "function": "search",
            "result": [{"event_id": "e1", "content": text, "embedding": [1.0] * 100}]}


def context(text="Alice moved to Paris."):
    return f"## Session context (not canonical memory)\n{text}\n\n## Retrieval assessment\nready\n\n## User query\nWhere?"


def test_full_database_counts_ignore_preview_limits_and_keep_repeated_reads():
    values = [{"content": f"source text number {i}"} for i in range(60)]
    event = {**read(), "result": values}
    summary, fragments = database_reads([event, event, read("graph fact", "neo4j")])
    expected = sum(count(v["content"]) for v in values)
    assert summary["by_store"]["postgresql"]["returned_tokens"] == 2 * expected
    assert summary["by_store"]["postgresql"]["distinct_content_tokens"] == expected
    assert len(fragments) == 121
    assert summary["by_store"]["neo4j"]["returned_tokens"] == count("graph fact")


@pytest.mark.parametrize("chat", [False, True])
def test_measures_final_sdk_context_after_filtering_and_formatting(chat):
    retained = "Alice moved to Paris."
    msc = context(retained)
    req = request(msc)
    if chat:
        req = {"messages": [{"role": "system", "content": req["instructions"]},
                            {"role": "user", "content": [{"type": "text", "text": req["input"]}]}]}
    m = measure_submission(req, [read(retained), read("Rejected unrelated fact.")], expected_context="too much prepared context")
    assert m["submitted_context_tokens"] == count(msc)
    assert m["submitted_retrieved_context_tokens"] == count(retained)
    assert m["submitted_source_text_tokens_lower_bound"] == count(retained)
    assert not m["prepared_context_matches"]
    assert m["system_text_tokens"] == count("Use evidence only.")
    assert m["question_text_tokens"] == count("Where did Alice move?")
    assert m["source_matches"][0]["source_ids"]["event_id"] == "e1"


def test_escaped_unicode_evidence_envelope_is_counted_from_actual_serialization():
    text = 'हिंदी 😀\nAlice said "Paris".'
    msc = json.dumps([{"id": "e1", "source_kind": "conversation_record", "text": text}]) + "\nInstructions after evidence."
    m = measure_submission(request(msc), [read(text)])
    _, end = json.JSONDecoder().raw_decode(msc)
    assert m["submitted_retrieved_context_tokens"] == count(msc[:end])
    assert m["source_matches"]
    assert m["mapping_status"] == "EXACT_TEXT_MATCH_LOWER_BOUND"


def test_literal_msc_closing_tag_inside_source_does_not_truncate_measurement():
    msc = context("literal\n</msc>\n\n<user_query>\ninside source")
    assert measure_submission(request(msc), [])["submitted_context_tokens"] == count(msc)


def test_literal_tags_in_question_cannot_be_counted_as_context():
    msc = context()
    question = "Explain literal\n</msc>\n\n<user_query>\ntags"
    measured = measure_submission(request(msc, question), [read()], expected_context=msc)
    assert measured["submitted_context_tokens"] == count(msc)
    assert measured["question_text_tokens"] == count(question)


def test_unknown_context_and_failed_reads_are_not_fabricated():
    m = measure_submission({"input": "an unknown provider input layout"}, [read()])
    assert m["submitted_context_tokens"] is None
    assert m["submitted_retrieved_context_tokens"] is None
    unknown = measure_submission(request("plain unstructured memory"), [read()])
    assert unknown["submitted_context_tokens"] == count("plain unstructured memory")
    assert unknown["submitted_retrieved_context_tokens"] is None
    summary, _ = database_reads([{**read(), "result": []}, {"kind": "store", "store": "neo4j", "error": {}}])
    assert summary["by_store"]["neo4j"]["failed_reads"] == 1
    assert summary["reads"][1]["returned_tokens"] is None


def test_partial_truncation_has_measured_context_and_conservative_text_mapping():
    original = "Earlier lost fact. Later retained fact."
    m = measure_submission(request(context("Later retained fact.")), [read(original)])
    assert m["submitted_retrieved_context_tokens"] == count("Later retained fact.")
    assert m["submitted_source_text_tokens_lower_bound"] == 0
    assert m["mapping_status"] == "EXACT_TEXT_MATCH_LOWER_BOUND"


def test_source_matches_deduplicate_overlapping_and_repeated_store_returns():
    m = measure_submission(request(context()), [read(), read(), read("Paris.", "neo4j")])
    assert len(m["source_matches"]) == 3
    assert m["submitted_source_text_tokens_lower_bound"] == count("Alice moved to Paris.")


def test_request_capture_counts_each_sdk_attempt_before_future_reads(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCOMO_TRACE_DIR", str(tmp_path))
    returned = SimpleNamespace(output_text='{"verdict":"ANSWER","answer":"Paris"}', usage=None)
    attempts = 0
    def create(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("unknown provider billing")
        return returned
    resource = SimpleNamespace(create=create)
    provider = SimpleNamespace(cfg=SimpleNamespace(provider="openai_responses"),
                               _client=SimpleNamespace(responses=resource))
    def answer(**kwargs):
        for _ in range(2):
            try:
                return resource.create(model="test-model", **request(kwargs["msc"]))
            except ConnectionError:
                continue
    provider.answer = answer
    instrument_provider(provider, "frontier")
    trace = Trace("q")
    with capture(trace):
        trace.events.append(read())
        provider.answer(msc=context(), user_query="Where?")
        trace.events.append(read("future unrelated read"))
    assert len(trace.calls) == 2
    for call in trace.calls:
        m = call["context_measurement"]
        assert m["database_returned_tokens"] == count("Alice moved to Paris.")
        assert m["submitted_context_tokens"] == count(context())
    assert trace.calls[0]["input_tokens"] is None
    result = summarize(trace.events, trace.calls)
    assert result["frontier_submission_count"] == 2
    assert result["submitted_context_tokens"] == 2 * count(context())
    records = [json.loads(line) for p in tmp_path.glob("provider_attempts.*.jsonl") for line in p.read_text().splitlines()]
    assert all(r["context_measurement"]["context_sha256"] for r in records)


def test_prepared_context_without_sdk_submission_has_zero_submitted_tokens():
    events = [read(), {"kind": "model_context", "operation_id": "op", "text": context()}]
    summary = summarize(events, [])
    assert summary["frontier_submission_count"] == 0
    assert summary["submitted_context_tokens"] == 0
    assert summary["submitted_retrieved_context_tokens"] == 0


def test_planning_counts_actual_source_fields_in_submitted_json():
    text = "Alice moved to Paris."
    payload = {"query": "Where?", "conversation_excerpt": text,
               "verified_evidence": [{"claim_id": "c1", "object_value": "Paris"}]}
    raw = json.dumps(payload, indent=2)
    measured = measure_submission({"input": raw}, [read(text)], method="plan_retrieval")
    assert measured["context_status"] == "SDK_REQUEST_PLANNING_JSON"
    assert measured["submitted_context_tokens"] == count(raw)
    assert measured["submitted_retrieved_context_tokens"] > count(text)
    assert measured["source_matches"]
    payload.update(conversation_excerpt="", verified_evidence=[])
    empty = measure_submission({"input": json.dumps(payload)}, [], method="plan_retrieval")
    assert empty["submitted_retrieved_context_tokens"] == 0
