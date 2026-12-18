"""Live audit keeps exact requests visible while excluding private runtime files."""

import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from benchmarks.lifecycle.ledger import append, atomic
from benchmarks.longmemeval.analysis import answer_metrics, summarize
from benchmarks.longmemeval.audit import question_body
from benchmarks.longmemeval.live import RunView, handler


def test_live_attempt_index_waits_for_complete_record_and_retains_full_text(tmp_path):
    path = tmp_path / "provider_attempts.1.jsonl"
    row = {"attempt_id": "call", "component": "ingestion", "state": "STARTED",
           "request": {"input": "full multiline\nsource 東京 " * 1000}}
    append(path, row)
    view = RunView(tmp_path)
    assert view.attempt("call")["request"] == row["request"]
    finished = {**row, "state": "FINISHED", "response_text": "model returned\n東京 <script>"}
    encoded = json.dumps(finished).encode() + b"\n"
    with path.open("ab") as stream:
        stream.write(encoded[:-3])
    assert view.attempt("call")["state"] == "STARTED"
    with path.open("ab") as stream:
        stream.write(encoded[-3:])
    assert view.attempt("call") == finished


def test_live_server_blocks_credentials_and_preserves_safe_attempt_payload(tmp_path):
    private = tmp_path / ".runtime"
    private.mkdir()
    (private / "credentials.env").write_text("SECRET=do-not-serve")
    atomic(tmp_path / "launch.json", {"questions": [], "expected_evaluations": 0})
    append(tmp_path / "provider_attempts.1.jsonl", {
        "attempt_id": "call", "component": "query", "state": "FINISHED",
        "request": {"input": "complete source\nand instructions", "api_key": "do-not-serve"},
        "response_text": "complete model output", "input_tokens": 10, "output_tokens": 4,
    })
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(RunView(tmp_path)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        for path in ("/.runtime/credentials.env", "/../.runtime/credentials.env", "/%2e%2e/.env"):
            with pytest.raises(HTTPError) as error:
                urlopen(base + path)
            assert error.value.code == 404
        with urlopen(base + "/api/attempt/call") as response:
            payload = response.read().decode()
            value = json.loads(payload)
            assert "do-not-serve" not in payload
            assert value["request"]["input"] == "complete source\nand instructions"
            assert value["response_text"] == "complete model output"
        with urlopen(base + "/api/status") as response:
            value = json.load(response)
            assert value["usage"]["query"]["attempts"] == 1
        with urlopen(base + "/api/metrics") as response:
            assert json.load(response)["overall"]["observed_judge_accuracy"] is None
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_question_view_distinguishes_fetched_data_submitted_context_and_response():
    detail = {
        "source_history": {"question_id": "q", "question_type": "multi-session",
                           "question": "What?", "answer": "reference"},
        "result": {"prediction": "returned <script>"}, "score": None,
        "judge_trace": None, "ingested_memory": {}, "source_provenance": [],
        "variants": [{"result": {"method": "native"}, "trace": {
            "events": [{"kind": "store", "store": "postgres_canonical", "function": "fetch",
                        "result": [{"text": "retrieved but filtered"}]},
                       {"kind": "model_context", "text": "only delivered memory\n東京"}],
            "calls": [{"request": {"input": "exact submitted request"},
                       "response_text": "exact raw response"}],
        }}],
    }
    page = question_body(detail)
    for text in ("retrieved but filtered", "only delivered memory\n東京", "exact submitted request", "exact raw response"):
        assert text in page
    assert "returned &lt;script&gt;" in page and "returned <script>" not in page


def test_overlap_diagnostics_measure_repeated_words_and_skip_abstention():
    result = {"status": "COMPLETE", "prediction": "BLUE, blue, red", "gold_answer": "Red blue"}
    scores = answer_metrics(result)
    assert scores["word_overlap"] == 2
    assert scores["token_precision"] == pytest.approx(2 / 3)
    assert scores["token_recall"] == 1
    assert scores["token_f1"] == pytest.approx(4 / 5)
    assert scores["rouge_l_f1"] == pytest.approx(2 / 5)
    assert answer_metrics({**result, "abstention": True}) == {"status": "JUDGE_RUBRIC_ONLY"}


def test_live_metrics_keep_partial_coverage_and_unknown_native_ranks():
    row = {"conversation_id": "one", "method": "native", "status": "COMPLETE",
           "prediction": "blue", "gold_answer": "Blue", "retrieval_metrics": {
               "status": "LOWER_BOUND", "fraction_recalled": 1.0, "at_5": None,
           }}
    questions = [{"id": "one", "question_id": "a"}, {"id": "two", "question_id": "b"}]
    analysis = summarize([row], [{"question_id": "a", "label": False}], questions)
    assert analysis["overall"]["expected"] == 2
    assert analysis["overall"]["observed_judge_accuracy"] == 0
    assert analysis["overall"]["answer_macro"]["token_f1"] == {"mean": 1, "n": 1}
    retrieval = analysis["retrieval_by_method"]["native"]["retrieved"]
    assert retrieval["coverage"]["fraction_recalled"]["mean"] == 1
    assert retrieval["ranked"]["at_5"]["f1"] == {"mean": None, "n": 0}
