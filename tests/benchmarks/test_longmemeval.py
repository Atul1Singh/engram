from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from benchmarks.lifecycle.ledger import atomic, read
from benchmarks.longmemeval.adapter import Provenance, native_index, pairs
from benchmarks.longmemeval.dataset import (
    TYPES,
    Dataset,
    History,
    date,
    instances,
    prepare,
    validate,
)
from benchmarks.longmemeval.metrics import recall
from benchmarks.longmemeval.vendor import prompt_builder, verify


def raw_question(index=0, kind="single-session-user", abstention=False):
    return {
        "question_id": f"q{index}" + ("_abs" if abstention else ""),
        "question_type": kind,
        "question": "What did I buy last week?",
        "answer": "reference-only-secret",
        "question_date": "2023/05/30 (Tue) 23:40",
        "haystack_session_ids": ["new", "old"],
        "haystack_dates": ["2023/05/29 (Mon) 12:00", "2023/05/01 (Mon) 12:00"],
        "haystack_sessions": [
            [
                {"role": "assistant", "content": "assistant evidence", "has_answer": True},
                {"role": "user", "content": "next user"},
            ],
            [
                {"role": "user", "content": "first user"},
                {"role": "assistant", "content": "first reply"},
            ],
        ],
        "answer_session_ids": ["new"],
    }


@pytest.fixture
def dataset(tmp_path):
    rows = [raw_question(i, TYPES[i % len(TYPES)], i >= 450) for i in range(500)]
    source = tmp_path / "source.json"
    source.write_text(json.dumps(rows))
    prepare(tmp_path / "dataset", source=source)
    return Dataset(tmp_path / "dataset")


def test_index_selection_and_integrity(dataset):
    pilot, validation, full = (dataset.select(p) for p in ("pilot", "validation", "full"))
    assert (len(pilot), len(validation), len(full)) == (35, 70, 500)
    assert set(pilot) <= set(validation) <= set(full)
    assert pilot == dataset.select("pilot")
    path = dataset.directory / dataset.by_id[pilot[0]]["file"]
    path.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        dataset.get(pilot[0])


def test_focused_profile_covers_all_dev_strata_with_official_judge(dataset):
    from benchmarks.longmemeval import evaluation_methods
    from benchmarks.longmemeval.scoring import judge_configuration
    from engram.config import FrontierLlmConfig

    selected = dataset.select("focused")
    assert len(selected) == 7
    assert {dataset.by_id[identity]["group"] for identity in selected} == {*TYPES, "abstention"}
    assert dataset.select("focused") == selected
    assert evaluation_methods("focused") == ("native",)
    judge = judge_configuration(FrontierLlmConfig(), "focused")
    assert (judge.provider, judge.model_path, judge.temperature, judge.max_tokens) == (
        "openai", "gpt-4o-2024-08-06", 0, 10,
    )


def test_official_judge_probe_rejects_failed_verdict(tmp_path, monkeypatch):
    from benchmarks.longmemeval import scoring
    from engram.config import FrontierLlmConfig

    monkeypatch.setattr(scoring, "Judge", lambda cfg: SimpleNamespace(
        complete=lambda **kwargs: "no", close=lambda: None,
    ))
    with pytest.raises(RuntimeError, match="judge preflight failed"):
        scoring.verify_official_judge(tmp_path, FrontierLlmConfig())
    result = json.loads((tmp_path / "official_judge_preflight.json").read_text())
    assert result["status"] == "FAILED"
    assert result["model"] == "gpt-4o-2024-08-06"


def test_chronology_roles_and_pairing():
    history = History(validate(raw_question()))
    assert [t.original_session_id for t in history.turns] == ["old", "old", "new", "new"]
    grouped = list(pairs(history.turns[:2]))
    assert grouped[0][0].role == "user" and grouped[0][1].role == "assistant"
    unmatched = list(pairs(history.turns[2:]))
    assert unmatched[0][0] is None and unmatched[1][1] is None
    assert "reference-only-secret" not in history.submitted_query
    assert "2023/05/30" in history.submitted_query


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r["haystack_dates"].pop(),
        lambda r: r["haystack_sessions"][0][0].__setitem__("role", "system"),
        lambda r: r["answer_session_ids"].append("missing"),
        lambda r: r["haystack_dates"].__setitem__(0, "not a date"),
    ],
)
def test_invalid_history_is_rejected(mutation):
    raw = raw_question()
    mutation(raw)
    with pytest.raises(ValueError):
        validate(raw)


def test_released_duplicate_ids_and_post_question_dates_are_preserved():
    from benchmarks.longmemeval.dataset import diagnostics

    raw = raw_question()
    raw["haystack_session_ids"][1] = "new"
    raw["haystack_dates"][0] = "2024-01-01"
    assert len(History(validate(raw)).sessions) == 2
    assert diagnostics(raw) == {
        "duplicate_session_occurrences": 1,
        "sessions_after_question_date": 1,
    }


@pytest.mark.parametrize("content", ["[{}", "[{},]", "[{}] garbage", "{}", "[{} {}]"])
def test_incremental_reader_rejects_invalid_json(tmp_path, content):
    path = tmp_path / "invalid.json"
    path.write_text(content)
    with pytest.raises(ValueError):
        list(instances(path))


def test_incremental_reader_handles_chunk_boundaries(tmp_path):
    path = tmp_path / "large.json"
    rows = [{"text": "雪" * 100000}, {"small": True}]
    path.write_text(json.dumps(rows, ensure_ascii=False))
    assert list(instances(path)) == rows


def test_session_provenance_does_not_invent_turn_attribution():
    history = History(raw_question())
    from benchmarks.lifecycle.adapter import session_id

    records = [{"conversation_id": history.id, "event_id": "pair", "original_session_id": "old"}]
    snapshot = {"postgres": {"memory_claims": [{"id": "claim", "source_event_id": "pair"}]}}
    provenance = Provenance(snapshot, records, history)
    assert provenance.row({"claim_id": "claim"}) == (["old"], True)
    message = history.turns[1]
    ids, turns, exact = provenance.context(
        {
            "sources": [
                {
                    "source_type": "session_turn",
                    "session_id": session_id(history.id, 1),
                    "turn_idx": native_index(message),
                    "role": "assistant",
                }
            ]
        }
    )
    assert (ids, turns, exact) == (["old"], [message.dia_id], True)
    assert provenance.context({"sources": [{"event_id": "pair"}]}) == (["old"], [], True)
    assert provenance.row({"claim_id": "missing"}) == ([], False)


def test_recall_any_all_and_unknown_rank():
    result = recall(["a", "a", "b"], ["a", "c"])
    assert result["any_hit"] and not result["all_hit"]
    assert result["fraction_recalled"] == 0.5
    assert result["at_5"]["mrr"] == 1
    assert recall(["a"], ["a"], exact=False)["at_5"] is None
    assert recall([], [], abstention=True)["status"] == "NOT_APPLICABLE_ABSTENTION"


def test_pinned_official_prompts():
    assert len(verify()["revision"]) == 40
    builder = prompt_builder()
    for category in TYPES:
        text = builder(category, "question", "answer", "prediction")
        assert "question" in text and "prediction" in text
    assert "rubric" in builder("single-session-preference", "q", "a", "p").lower()
    assert "off-by-one" in builder("temporal-reasoning", "q", "a", "p")
    assert "unanswerable" in builder("single-session-user", "q", "a", "p", abstention=True)


def test_native_ingestion_preserves_both_roles_and_resume(tmp_path, monkeypatch):
    import engram.api.app as app
    from benchmarks.longmemeval import adapter
    from engram.session.manager import SessionState

    history = History(raw_question())
    saved, events, requests = {}, {}, []
    manager = SimpleNamespace(
        _persist=lambda current: saved.update(payload=current.to_payload()),
        needs_compaction=lambda _: False,
    )
    control = SimpleNamespace(
        get_session_state=lambda *_args, **_kwargs: saved.get("payload"),
        get_event=lambda identity, **_: events.get(identity),
    )
    state = SimpleNamespace(control_plane=control)
    monkeypatch.setattr(adapter, "use_tenant", lambda *_: "tenant")
    monkeypatch.setattr(adapter, "manager_for", lambda *_: manager)

    def ingest(req):
        identity = f"event-{len(requests)}"
        requests.append(req)
        events[identity] = {"session_id": req.session_id, "payload": req.model_dump(mode="json")}
        return SimpleNamespace(body=json.dumps({"event_id": identity}).encode())

    monkeypatch.setattr(app, "ingest", ingest)
    progress = SimpleNamespace(update=lambda **_: None)
    adapter.ingest_session(state, history, 1, tmp_path, progress)
    adapter.ingest_session(state, history, 1, tmp_path, progress)
    assert len(requests) == 1
    req = requests[0]
    assert (
        "first user" in req.turn_pair.user.content
        and "first reply" in req.turn_pair.assistant.content
    )
    assert "reference-only-secret" not in req.model_dump_json()
    assert "has_answer" not in req.model_dump_json()
    assert [t.role for t in SessionState.from_payload(saved["payload"]).turns] == [
        "user",
        "assistant",
    ]
    assert len(read(tmp_path / "provenance" / f"{history.id}.jsonl")[0]["messages"]) == 2


def test_evaluation_restores_every_variant_and_injects_question_clock(tmp_path, monkeypatch):
    import engram.retrieval.orchestrator as orchestrator
    from benchmarks.longmemeval import evaluation
    from engram.retrieval.orchestrator import QueryResult, RetrievalMetadata

    history = History(raw_question())
    atomic(tmp_path / "run_manifest.json", {"expected_evaluations": 6})
    restored, queries, plans = [], [], []
    monkeypatch.setattr(evaluation, "restore", lambda *_: restored.append(True) or {"postgres": {}})
    monkeypatch.setattr(evaluation, "fingerprint", lambda *_: {"pg": "unchanged"})
    monkeypatch.setattr(evaluation, "use_tenant", lambda *_: "tenant")

    @contextmanager
    def readonly(*_):
        yield SimpleNamespace(
            cfg=SimpleNamespace(retrieval=SimpleNamespace(max_l1_vector_results=12)), planner=None
        )

    def query(ctx, **kwargs):
        queries.append(kwargs)
        assert ctx.planner._now() == date(history.raw["question_date"])
        return QueryResult("answer", RetrievalMetadata())

    monkeypatch.setattr(evaluation, "readonly_context", readonly)
    monkeypatch.setattr(orchestrator, "run_query", query)
    monkeypatch.setattr(
        evaluation, "compare", lambda ctx, plan, *_: plans.append(plan) or ([], [], {})
    )
    progress = SimpleNamespace(update=lambda **_: None)
    evaluation.evaluate(None, history, tmp_path, progress)
    evaluation.evaluate(None, history, tmp_path, progress)
    assert len(restored) == 6 and len(queries) == 1 and len(plans) == 5
    assert queries[0]["session_id"].startswith("longmemeval-query-")
    assert all(plan.max_candidates == 20 for plan in plans)
    assert len(read(tmp_path / "result_rows.jsonl")) == 6


def test_operational_failure_never_receives_abstention_credit(tmp_path, dataset):
    from benchmarks.longmemeval.scoring import score

    identity = next(row["id"] for row in dataset.catalog if row["group"] == "abstention")
    history = dataset.get(identity)
    atomic(tmp_path / "run_manifest.json", {"judge": {"upstream": verify()}})
    from benchmarks.lifecycle.ledger import append

    append(
        tmp_path / "result_rows.jsonl",
        {
            "method": "native",
            "question_id": history.raw["question_id"],
            "status": "FAILED",
            "prediction": None,
        },
    )
    judge = SimpleNamespace(
        complete=lambda **_: pytest.fail("Must not judge an operational failure")
    )
    score(tmp_path, dataset, None, judge=judge)
    assert not read(tmp_path / "scores.jsonl")
    assert not (tmp_path / "hypotheses.jsonl").read_text()


def test_scoring_is_resumable_and_offline_reports_do_not_call_models(tmp_path, dataset):
    from benchmarks.lifecycle.ledger import append
    from benchmarks.longmemeval.scoring import score

    identity = dataset.select("pilot")[0]
    history = dataset.get(identity)
    atomic(tmp_path / "run_manifest.json", {"judge": {"upstream": verify()}})
    append(
        tmp_path / "result_rows.jsonl",
        {
            "evaluation_id": "eval",
            "conversation_id": identity,
            "method": "native",
            "question_id": history.raw["question_id"],
            "status": "COMPLETE",
            "prediction": "a real answer",
        },
    )
    calls = []
    judge = SimpleNamespace(complete=lambda **kwargs: calls.append(kwargs) or "yes")
    score(tmp_path, dataset, None, judge=judge)
    score(tmp_path, dataset, None, judge=judge)
    assert len(calls) == 1 and read(tmp_path / "scores.jsonl")[0]["label"] is True
    assert json.loads((tmp_path / "hypotheses.jsonl").read_text()) == {
        "question_id": history.raw["question_id"],
        "hypothesis": "a real answer",
    }


def test_complete_report_exports_traces_and_missing_scores_block_completion(
    tmp_path, dataset, monkeypatch
):
    from benchmarks.lifecycle.ledger import append, append_trace
    from benchmarks.lifecycle.observer import Trace, summarize_usage
    from benchmarks.longmemeval import METHODS
    from benchmarks.longmemeval.report import generate
    from benchmarks.longmemeval.scoring import score

    identity = dataset.catalog[0]["id"]
    history = dataset.get(identity)
    atomic(
        tmp_path / "run_manifest.json",
        {
            "selected_ids": [identity],
            "judge": {"upstream": verify()},
            "dataset_index_sha256": dataset.manifest["index_sha256"],
        },
    )
    for name in ("validation", "isolation_manifest", "stack_verified", "provider_preflight"):
        atomic(tmp_path / f"{name}.json", {"status": "PASSED"})
    for method in METHODS:
        key = f"{identity}:{method}"
        trace = Trace(key, evaluation_id=key, qa_id=history.raw["question_id"])
        archive = append_trace(tmp_path, trace)
        append(
            tmp_path / "result_rows.jsonl",
            {
                "conversation_id": identity,
                "question_id": history.raw["question_id"],
                "evaluation_id": key,
                "trace_id": trace.identity,
                "trace_archive": archive["trace_archive"],
                "trace_archive_sha256": archive["trace_archive_sha256"],
                "method": method,
                "question_type": history.raw["question_type"],
                "abstention": False,
                "question": history.raw["question"],
                "question_date": history.raw["question_date"],
                "gold_answer": history.raw["answer"],
                "prediction": "<script>unsafe</script>",
                "status": "COMPLETE",
                "error": None,
                "total_latency_ms": 25,
                "retrieved_sessions": [],
                "delivered_sessions": [],
                "retrieval_metrics": recall([], ["new"]),
                "delivery_metrics": recall([], ["new"], exact=False),
                "usage": summarize_usage([]),
                "context_tokens": {"context_unavailable_attempts": 0},
            },
        )
        atomic(
            tmp_path / "verified_blocks" / f"{identity}-{method}.json",
            {"status": "VERIFIED", "before": {"pg": "same"}, "after": {"pg": "same"}},
        )
    score(tmp_path, dataset, None, judge=SimpleNamespace(complete=lambda **_: "yes"))
    first = generate(tmp_path)
    assert first["status"] == "COMPLETE" and first["accuracy"] == 1
    assert first["expected_questions"] == 1 and first["executed"] == 6
    assert "&lt;script&gt;" in (tmp_path / "questions" / f"{identity}.html").read_text()
    assert generate(tmp_path)["accuracy"] == first["accuracy"]
    (tmp_path / "scores.jsonl").write_text("")
    incomplete = generate(tmp_path)
    assert incomplete["status"] == "INCOMPLETE"
    assert incomplete["accuracy"] is None
    assert "MISSING_JUDGE_SCORE" in incomplete["issues"]


def test_abandoned_commands_do_not_execute_on_resume(tmp_path):
    from benchmarks.longmemeval.__main__ import recover_commands

    request = tmp_path / "commands/old.request.json"
    atomic(request, {"action": "evaluate"})
    recover_commands(tmp_path)
    reply = request.with_name("old.response.json")
    assert json.loads(reply.read_text())["status"] == "INCOMPLETE"
    recover_commands(tmp_path)
    assert len(read(tmp_path / "command_recovery.jsonl")) == 1


def test_judge_sdk_capture_separates_role_and_records_real_usage(tmp_path, monkeypatch):
    import httpx
    import openai

    from benchmarks.lifecycle.observer import Trace, capture
    from benchmarks.longmemeval.scoring import Judge
    from engram.config import FrontierLlmConfig

    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "resp-test",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "judge-model",
                "output": [
                    {
                        "id": "msg-test",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "yes", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 100, "output_tokens": 2, "total_tokens": 102},
            },
        )

    original = openai.OpenAI

    def client(**kwargs):
        return original(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

    monkeypatch.setattr(openai, "OpenAI", client)
    monkeypatch.setenv("LOCOMO_TRACE_DIR", str(tmp_path))
    judge = Judge(
        FrontierLlmConfig(
            provider="openai_responses",
            model_path="judge-model",
            api_base="https://judge.invalid/v1",
            api_key="test-secret",
        )
    )
    trace = Trace("judge-sdk", component="judge")
    try:
        with capture(trace):
            assert judge.complete(user_prompt="An upstream rubric") == "yes"
    finally:
        judge.close()
    assert requests[0]["input"] == "An upstream rubric"
    assert trace.calls[0]["provider_role"] == "judge"
    assert trace.calls[0]["provider_input_tokens"] == 100
    assert "test-secret" not in json.dumps(trace.to_dict())
    journals = [row for path in tmp_path.glob("provider_attempts.*.jsonl") for row in read(path)]
    assert [row["state"] for row in journals] == ["STARTED", "FINISHED"]
