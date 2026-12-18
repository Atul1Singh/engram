import json
import stat
from types import SimpleNamespace

import pytest

from benchmarks.lifecycle import infrastructure, preflight
from benchmarks.lifecycle.__main__ import provider_preflight
from benchmarks.lifecycle.ledger import read
from engram.models.core import CoreModelError


class ProviderError(Exception):
    def __init__(self, status):
        self.status_code = status
        super().__init__("Sensitive provider error details must not be recorded")


def test_probes_both_roles_without_creating_ingestion_or_query_records(tmp_path):
    calls = []
    def core(**kwargs):
        calls.append(("core", kwargs))
        return SimpleNamespace(output={"ready": True})
    def frontier(**kwargs):
        calls.append(("frontier", kwargs))
        return SimpleNamespace(verdict="ANSWER", answer="READY.")
    result = preflight.probe(SimpleNamespace(complete=core), SimpleNamespace(answer=frontier), tmp_path)
    assert result["status"] == "PASSED"
    assert [role for role, _ in calls] == ["core", "frontier"]
    assert result["component"] == "provider_preflight"
    assert not (tmp_path / "provenance.jsonl").exists()
    assert not (tmp_path / "result_rows.jsonl").exists()
    assert read(tmp_path / "provider_preflight.jsonl")[0]["status"] == "PASSED"


@pytest.mark.parametrize("status,reason", [(401, "AUTHENTICATION_FAILED"), (403, "AUTHORIZATION_FAILED"),
    (429, "RATE_LIMITED"), (503, "PROVIDER_UNAVAILABLE")])
def test_failed_core_probe_stops_before_frontier_and_sanitizes_errors(tmp_path, status, reason):
    def failed(**kwargs):
        try:
            raise ProviderError(status)
        except ProviderError as error:
            raise CoreModelError("Contains sensitive provider response") from error
    def must_not_call(**kwargs):
        raise AssertionError("Frontier must not run after a failed core check")
    result = preflight.probe(SimpleNamespace(complete=failed), SimpleNamespace(answer=must_not_call), tmp_path)
    assert result["status"] == "FAILED" and result["reason"] == reason
    assert result["failed_role"] == "core"
    serialized = (tmp_path / "provider_preflight.json").read_text()
    assert "sensitive" not in serialized.lower()
    assert result["error_chain"][-1]["status_code"] == status


def test_frontier_failure_is_not_hidden_by_core_success(tmp_path):
    def frontier(**kwargs):
        raise ProviderError(401)
    result = preflight.probe(SimpleNamespace(complete=lambda **k: SimpleNamespace(output={"ready": True})),
                             SimpleNamespace(answer=frontier), tmp_path)
    assert result["failed_role"] == "frontier"
    assert result["reason"] == "AUTHENTICATION_FAILED"


def test_malformed_successful_response_is_not_provider_readiness(tmp_path):
    result = preflight.probe(SimpleNamespace(complete=lambda **k: SimpleNamespace(output={"ready": False})), None, tmp_path)
    assert result["status"] == "FAILED" and result["reason"] == "MODEL_PROBE_FAILED"


def test_host_refuses_missing_or_failed_probe_report(tmp_path, monkeypatch):
    import benchmarks.lifecycle.__main__ as controller
    monkeypatch.setattr(controller, "compose", lambda *a, **k: SimpleNamespace(returncode=2, stdout="", stderr=""))
    (tmp_path / "provider_preflight.json").write_text(json.dumps({"status": "FAILED", "reason": "AUTHENTICATION_FAILED"}))
    with pytest.raises(preflight.ProviderPreflightError) as error:
        provider_preflight(tmp_path)
    assert error.value.reason == "AUTHENTICATION_FAILED"
    assert (tmp_path / "provider_preflight.log").exists()


def test_host_launches_only_one_off_probe_without_backend_dependencies(tmp_path, monkeypatch):
    import benchmarks.lifecycle.__main__ as controller
    commands = []
    def compose(directory, *args, **kwargs):
        commands.append(args)
        (directory / "provider_preflight.json").write_text(json.dumps({"status": "PASSED"}))
        return SimpleNamespace(returncode=0, stdout="PASSED", stderr="")
    monkeypatch.setattr(controller, "compose", compose)
    provider_preflight(tmp_path)
    assert commands == [("run", "--rm", "--no-deps", "preflight")]


def test_failed_preflight_prevents_worker_start_and_dialogue_ingestion(tmp_path, monkeypatch):
    import benchmarks.lifecycle.__main__ as controller
    commands = []
    monkeypatch.setattr(controller, "prepare", lambda *a: None)
    monkeypatch.setattr(controller, "manifest", lambda *a, **kw: {})
    monkeypatch.setattr(controller, "recover_offline", lambda *a: None)
    def compose(directory, *args, **kwargs):
        commands.append(args)
        if args[0] == "ps":
            return SimpleNamespace(stdout="", returncode=0)
        raise AssertionError("No service may start after rejected authentication")
    monkeypatch.setattr(controller, "compose", compose)
    def rejected(directory):
        raise preflight.ProviderPreflightError("AUTHENTICATION_FAILED")
    monkeypatch.setattr(controller, "provider_preflight", rejected)
    with pytest.raises(preflight.ProviderPreflightError):
        controller._run("pilot", tmp_path, "unused", skip_validation=True)
    assert commands == [("ps", "--all", "--format", "json")]
    assert not (tmp_path / "provenance.jsonl").exists()


def test_actual_sdk_probe_attempts_are_accounted_separately_from_qa(tmp_path, monkeypatch):
    from benchmarks.lifecycle.observer import instrument_provider
    from benchmarks.lifecycle.report import accounting
    monkeypatch.setenv("LOCOMO_TRACE_DIR", str(tmp_path))
    def provider(role):
        response = SimpleNamespace(output_text='{"ready":true}', usage={"input_tokens": 5, "output_tokens": 1})
        resource = SimpleNamespace(create=lambda **k: response)
        result = SimpleNamespace(cfg=SimpleNamespace(provider="openai_responses"),
                                 _client=SimpleNamespace(responses=resource))
        def complete(**kwargs):
            resource.create(model="configured-model", instructions="Readiness", input="Readiness")
            return SimpleNamespace(output={"ready": True})
        def answer(**kwargs):
            resource.create(model="configured-model", instructions="Readiness",
                            input="<msc>\n" + kwargs["msc"] + "\n</msc>\n\n<user_query>\nReady?\n</user_query>")
            return SimpleNamespace(verdict="ANSWER", answer="READY")
        if role == "core":
            result.complete = complete
        else:
            result.answer = answer
        return instrument_provider(result, role)
    result = preflight.probe(provider("core"), provider("frontier"), tmp_path)
    assert result["usage"]["known_total_tokens"] == 12
    totals = accounting(tmp_path, verify_archives=True)
    assert totals["status"] == "RECONCILED"
    assert set(totals["components"]) == {"provider_preflight"}
    assert totals["components"]["provider_preflight"]["known_total_tokens"] == 12


def test_key_rotation_preserves_frozen_endpoint_and_database_credentials(tmp_path, monkeypatch):
    import engram.config as config
    monkeypatch.setattr(infrastructure, "ROOT", tmp_path)
    monkeypatch.setattr(config, "configuration_environment", lambda *a: {"MODEL_KEY": "updated-model-key", "MODEL_BASE": "changed-endpoint"})
    runtime = tmp_path / ".runtime"
    runtime.mkdir()
    (runtime / "config.yaml").write_text('core_model:\n  api_key: ${MODEL_KEY}\n  api_base: ${MODEL_BASE}\n')
    credentials = runtime / "credentials.env"
    infrastructure.write_private_env(credentials, {"MODEL_KEY": "old-key", "MODEL_BASE": "frozen-endpoint", "ENGRAM_DATABASE_URL": "isolated-database"})
    infrastructure.refresh_model_credentials(runtime, tmp_path / "config.yaml")
    assert infrastructure.dotenv(credentials) == {"MODEL_KEY": "updated-model-key", "MODEL_BASE": "frozen-endpoint", "ENGRAM_DATABASE_URL": "isolated-database"}
    assert stat.S_IMODE(credentials.stat().st_mode) == 0o600


def test_multiline_credential_is_rejected_without_destroying_existing_file(tmp_path):
    path = tmp_path / "credentials.env"
    infrastructure.write_private_env(path, {"MODEL_KEY": "valid"})
    before = path.read_bytes()
    with pytest.raises(ValueError, match="multiline credential"):
        infrastructure.write_private_env(path, {"MODEL_KEY": "invalid\nvalue"})
    assert path.read_bytes() == before


def test_missing_rotated_key_does_not_reuse_stale_credentials(tmp_path, monkeypatch):
    import engram.config as config
    monkeypatch.setattr(infrastructure, "ROOT", tmp_path)
    monkeypatch.setattr(config, "configuration_environment", lambda *a: {})
    runtime = tmp_path / ".runtime"
    runtime.mkdir()
    (runtime / "config.yaml").write_text('core_model:\n  api_key: ${MODEL_KEY}\n')
    path = runtime / "credentials.env"
    infrastructure.write_private_env(path, {"MODEL_KEY": "old-key"})
    with pytest.raises(RuntimeError, match="Missing model environment variable"):
        infrastructure.refresh_model_credentials(runtime, tmp_path / "config.yaml")
    assert infrastructure.dotenv(path)["MODEL_KEY"] == "old-key"


def test_sdk_authentication_failure_sets_stop_marker_without_secret_details(tmp_path, monkeypatch):
    from benchmarks.lifecycle.observer import Trace, capture, instrument_provider
    monkeypatch.setenv("LOCOMO_TRACE_DIR", str(tmp_path))
    def create(**kwargs):
        raise ProviderError(401)
    resource = SimpleNamespace(create=create)
    provider = SimpleNamespace(cfg=SimpleNamespace(provider="openai_responses"),
                               _client=SimpleNamespace(responses=resource))
    provider.complete = lambda **kwargs: resource.create(model="configured-model", input="probe")
    instrument_provider(provider, "core")
    with capture(Trace("ingestion", component="ingestion")), pytest.raises(ProviderError):
        provider.complete()
    marker = json.loads((tmp_path / "provider_access_failure.json").read_text())
    assert marker["status_code"] == 401 and marker["component"] == "ingestion"
    assert "sensitive" not in json.dumps(marker).lower()
    with pytest.raises(preflight.ProviderAccessError) as error:
        preflight.check_provider_access(tmp_path)
    assert error.value.reason == "AUTHENTICATION_FAILED"


def test_access_marker_blocks_ingestion_rpc_before_queueing_requests(tmp_path):
    import benchmarks.lifecycle.__main__ as controller
    (tmp_path / "provider_access_failure.json").write_text('{"status_code":403}')
    with pytest.raises(preflight.ProviderAccessError):
        controller.rpc(tmp_path, "ingest", conversation="conv-26", session=2)
    assert not (tmp_path / "commands").exists()


def test_access_marker_clears_only_after_both_providers_pass(tmp_path, monkeypatch):
    import benchmarks.lifecycle.__main__ as controller
    marker = tmp_path / "provider_access_failure.json"
    marker.write_text('{"status_code":401}')
    report = tmp_path / "provider_preflight.json"
    report.write_text('{"status":"FAILED","reason":"AUTHENTICATION_FAILED"}')
    monkeypatch.setattr(controller, "compose", lambda *a, **k: SimpleNamespace(returncode=2, stdout="", stderr=""))
    with pytest.raises(preflight.ProviderPreflightError):
        provider_preflight(tmp_path)
    assert marker.exists()
    report.write_text('{"status":"PASSED"}')
    monkeypatch.setattr(controller, "compose", lambda *a, **k: SimpleNamespace(returncode=0, stdout="", stderr=""))
    provider_preflight(tmp_path)
    assert not marker.exists()
