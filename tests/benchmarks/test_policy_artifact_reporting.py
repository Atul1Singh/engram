import pytest

from benchmarks.lifecycle.infrastructure import prepare
from benchmarks.lifecycle.report import extraction_counts


def test_processing_plan_keys_and_claim_reviews_own_new_event_counts():
    event = {"event_id": "event", "status": "COMPLETE"}
    plan = {"fingerprint": "policy", "keys": {stage: stage + ":policy" for stage in ("gate", "extract", "typed")}}
    values = {"processing-plan-v1": plan, "gate:policy": {"store": True},
              "extract:policy": {"triplets": [{}, {}]}, "typed:policy": {"triplets": [{}]},
              "extract-v1": {"triplets": [{}, {}, {}, {}]},
              "claim-support-v1:bound": {"counts": {"accepted": 1, "rejected": 1, "deferred": 0}}}
    artifacts = {("event", key): {"payload": value} for key, value in values.items()}
    row = extraction_counts(event, artifacts, {})
    assert row["extracted_triplets"] == 2
    assert row["normalized_extracted_triplets"] == 1
    assert row["processing_policy_fingerprint"] == "policy"
    assert row["claims_accepted"] == 1 and row["claims_rejected"] == 1
    artifacts.pop(("event", "extract:policy"))
    assert extraction_counts(event, artifacts, {"event": {"triplets": [{}, {}]}})["extracted_triplets"] is None


def test_multiple_review_artifacts_remain_unknown_instead_of_double_counting():
    artifacts = {("event", f"claim-support-v1:{n}"): {"payload": {"counts": {"accepted": 1}}} for n in range(2)}
    row = extraction_counts({"event_id": "event", "status": "COMPLETE"}, artifacts, {})
    assert row["claims_accepted"] is None
    assert row["claim_verification_status"] == "UNAVAILABLE"


def test_verified_metrics_survive_later_artifact_retention(tmp_path):
    import gzip
    import json

    from benchmarks.lifecycle.ledger import append, atomic, digest
    from benchmarks.lifecycle.report import ingestion_rows, preserve_ingestion_metrics

    payload = {"turn_pair": {"user": {"content": "retained"}, "assistant": {"content": ""}}}
    event = {"event_id": "event", "status": "COMPLETE", "payload": payload, "retry_count": 0,
             "created_at": "2023-01-01T00:00:00+00:00", "processed_at": "2023-01-01T00:00:01+00:00"}
    artifact = {"event_id": "event", "artifact_type": "EXTRACTION", "artifact_key": "extract-v1",
                "payload": {"triplets": [{}, {}]}}
    old = tmp_path / "checkpoints/conv-test/session-001.json.gz"
    old.parent.mkdir(parents=True)
    data = {"postgres": {"events": [event], "ingest_artifacts": [artifact]}}
    with gzip.open(old, "wt") as stream:
        json.dump(data, stream)
    atomic(old.with_suffix(".manifest.json"), {"conversation_id": "conv-test", "cutoff": 1})
    preserve_ingestion_metrics(data, old)
    append(tmp_path / "provenance.jsonl", {"event_id": "event", "conversation_id": "conv-test",
           "session": 1, "content_sha256": digest("retained")})
    new = old.parent / "completed.json.gz"
    data["postgres"]["ingest_artifacts"] = []
    with gzip.open(new, "wt") as stream:
        json.dump(data, stream)
    atomic(new.with_suffix(".manifest.json"), {"conversation_id": "conv-test", "cutoff": 2, "final": True})
    row = ingestion_rows(tmp_path)[0]
    assert row["extracted_triplets"] == 2
    assert row["measurement_checkpoint"] == "checkpoints/conv-test/session-001.json.gz"


def test_resume_refuses_another_image_or_compose_project(tmp_path, monkeypatch):
    runtime = tmp_path / ".runtime"
    runtime.mkdir()
    (runtime / "compose.env").write_text("LOCOMO_IMAGE=wrong\nLOCOMO_PROJECT=wrong\n")
    with pytest.raises(RuntimeError, match="changed image tag or Compose project"):
        prepare(tmp_path, "unused-config", "engram-lifecycle-test")


def test_stage_tracker_preserves_completed_phases_and_current_failure(tmp_path):
    import json

    from benchmarks.lifecycle.__main__ import track_stage

    track_stage(tmp_path, "pilot", "COMPLETE", executed=193, expected=193)
    track_stage(tmp_path, "validation", "INCOMPLETE", reason="readiness failed")
    status = json.loads((tmp_path / "execution_status.json").read_text())
    assert status["current_stage"] == "validation"
    assert status["stages"]["pilot"]["executed"] == 193
    assert status["stages"]["validation"]["status"] == "INCOMPLETE"


@pytest.mark.parametrize("setting", [{}, {"enabled": True, "evidence_mode": "legacy"},
    {"enabled": True, "evidence_mode": "enforce", "require_temporal": False},
    {"enabled": True, "evidence_mode": "enforce", "require_temporal": True, "allow_filesystem_runtime": True}])
def test_new_benchmark_refuses_non_temporal_or_legacy_ingestion(tmp_path, setting):
    import yaml
    source = tmp_path / "config.yaml"
    source.write_text(yaml.safe_dump({"_benchmark_config_frozen": True, "canonical_memory": setting}))
    with pytest.raises(RuntimeError, match="strict canonical memory and Temporal"):
        prepare(tmp_path / "run", source, "engram-lifecycle-test")
