from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import run_longmemeval as benchmark
from benchmarks.engram_client import EngramError
from engram.api.schemas import MAX_CONTENT_LENGTH


def test_replay_payload_orders_sessions_and_keeps_oversized_turn_content():
    today = "2023/05/02 (Tue) 09:00"
    yesterday = "2023/05/01 (Mon) 09:00"
    long_answer = "x" * MAX_CONTENT_LENGTH + "y" * MAX_CONTENT_LENGTH
    sample = {
        "haystack_dates": [today, yesterday, yesterday],
        "haystack_sessions": [
            [{"role": "user", "content": "latest"}],
            [{"role": "assistant", "content": long_answer, "has_answer": True}],
            [{"role": "user", "content": "same timestamp"}],
        ],
    }

    pairs = list(benchmark.turn_pairs(sample))
    answer_chunks = pairs[:3]
    assert [p["session_id"] for p in pairs] == ["s001"] * 3 + ["s002", "s000"]
    assert all(p["user_content"] == "" for p in answer_chunks)
    assert all(len(p["assistant_content"]) <= MAX_CONTENT_LENGTH for p in answer_chunks)
    assert "".join(p["assistant_content"].split("\n", 1)[1] for p in answer_chunks) == long_answer
    assert all("has_answer" not in p for p in pairs)
    assert len({(p["session_id"], p["user_turn_idx"]) for p in pairs}) == len(pairs)


def test_waits_for_projection_and_accepts_a_gate_skip(monkeypatch):
    monkeypatch.setattr(benchmark.time, "sleep", lambda _seconds: None)
    states = iter([
        {"status": "COMPLETE", "projection_status": "PENDING"},
        {"status": "COMPLETE", "projection_status": "INDEXED"},
        {"status": "GATED_SKIP", "projection_status": "PENDING"},
        {"status": "COMPLETE", "projection_status": "FAILED"},
    ])
    client = SimpleNamespace(get_event=lambda _event_id: next(states))

    assert benchmark.wait_for_event(client, "stored", 1) == "COMPLETE"
    assert benchmark.wait_for_event(client, "skipped", 1) == "GATED_SKIP"
    with pytest.raises(EngramError, match="projection=FAILED"):
        benchmark.wait_for_event(client, "failed", 1)


def test_summary_keeps_ungraded_predictions_out_of_accuracy(tmp_path: Path):
    path = tmp_path / "cases"
    path.mkdir()
    sample = {
        "events": [],
        "question_type": "single-session-user",
        "abstention": False,
        "hypothesis": "sample answer",
        "retrieval_metadata": {},
        "query_seconds": 1.0,
    }
    benchmark.write_json(path / "0000.json", {**sample, "question_id": "answered", "correct": True})
    benchmark.write_json(path / "0001.json", {**sample, "question_id": "pending_abs", "abstention": True})
    summary = benchmark.summarize(tmp_path, {
        "expected": 2, "question_types": ["single-session-user"],
    })

    assert summary["predictions"] == 2
    assert summary["overall_among_graded"] == {"graded": 1, "correct": 1, "accuracy": 1.0}
    assert summary["abstention"]["accuracy"] is None
    assert summary["full_benchmark"] is False
