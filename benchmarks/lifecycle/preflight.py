"""Authenticated model readiness before accepting any benchmark dialogue.

Probes use the configured native providers and their normal request adapters.
They never ingest records or contribute to QA scores. Usage is journalled under
provider_preflight, separately from ingestion, queries and semantic audits.
"""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from .ledger import Progress, append, append_trace, atomic
from .observer import Trace, capture, error_info, instrument_provider, summarize_usage


class ProviderPreflightError(RuntimeError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(f"Model preflight failed ({reason}); see provider_preflight.json")


class ProviderAccessError(RuntimeError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(f"Provider access failed ({reason}); see provider_access_failure.json")


def check_provider_access(directory):
    path = Path(directory) / "provider_access_failure.json"
    if path.exists():
        report = json.loads(path.read_text())
        reason = report.get("reason") or ("AUTHENTICATION_FAILED" if report.get("status_code") == 401 else "AUTHORIZATION_FAILED")
        raise ProviderAccessError(reason)


def failure_reason(error):
    """Inspect exception causes without persisting messages, headers or keys."""
    current, seen, chain = error, set(), []
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(error_info(current))
        current = current.__cause__ or current.__context__
    statuses = [e["status_code"] for e in chain if e.get("status_code") is not None]
    status = statuses[-1] if statuses else None
    reason = {401: "AUTHENTICATION_FAILED", 403: "AUTHORIZATION_FAILED", 429: "RATE_LIMITED"}.get(status)
    if reason is None:
        reason = "PROVIDER_UNAVAILABLE" if status and status >= 500 else "MODEL_PROBE_FAILED"
    return reason, chain


def probe(core, frontier, directory):
    directory = Path(directory)
    trace = Trace("provider-preflight:" + uuid.uuid4().hex, component="provider_preflight")
    results = []
    record = {"status": "FAILED", "component": "provider_preflight", "providers": results}
    role = "core"
    with capture(trace):
        try:
            trace.stage = "CORE_PREFLIGHT"
            result = core.complete(
                system_prompt='Readiness probe. Return only the JSON object {"ready": true}.',
                user_prompt="Confirm that this configured model can return structured JSON.",
                output_schema={"type": "object", "properties": {"ready": {"type": "boolean"}},
                               "required": ["ready"], "additionalProperties": False})
            if not isinstance(result.output, dict) or result.output.get("ready") is not True:
                raise ValueError("Invalid readiness response")
            results.append({"role": role, "status": "PASSED"})
            role = "frontier"
            trace.stage = "FRONTIER_PREFLIGHT"
            result = frontier.answer(
                system_prompt=(
                    "Readiness probe. Answer using only the supplied readiness marker. "
                    'Set the JSON "answer" field to the single word READY and nothing else.'
                ),
                msc='[{"source_kind":"preflight","text":"The readiness marker is READY."}]',
                user_query="What is the readiness marker?", allow_need_more=False)
            if result.verdict != "ANSWER" or not re.search(r"\bREADY\b", (result.answer or "").upper()):
                raise ValueError("Invalid frontier readiness response")
            results.append({"role": role, "status": "PASSED"})
            record.update(status="PASSED", reason=None)
        except Exception as error:
            reason, chain = failure_reason(error)
            record.update(reason=reason, failed_role=role, error_chain=chain)
            results.append({"role": role, "status": "FAILED"})
    record.update(usage=summarize_usage(trace.calls), trace=append_trace(directory, trace))
    append(directory / "provider_preflight.jsonl", record)
    atomic(directory / "provider_preflight.json", record)
    return record


def main():
    from engram.models.providers import build_providers

    from .infrastructure import assert_isolated

    cfg = assert_isolated()
    directory = Path("/results")
    progress = Progress(directory, phase="provider_preflight")
    try:
        try:
            core, frontier = build_providers(cfg.core_model, cfg.frontier_llm)
            record = probe(instrument_provider(core, "core"), instrument_provider(frontier, "frontier"), directory)
        except Exception as error:
            reason, chain = failure_reason(error)
            record = {"status": "FAILED", "reason": reason, "error_chain": chain, "providers": []}
            atomic(directory / "provider_preflight.json", record)
        progress.update(phase="provider_preflight", status="RUNNING" if record["status"] == "PASSED" else "INCOMPLETE",
                        preflight_status=record["status"], preflight_reason=record.get("reason"))
        print(json.dumps({k: record.get(k) for k in ("status", "reason", "failed_role", "providers")}), flush=True)
    finally:
        progress.close("STOPPED")
    return 0 if record["status"] == "PASSED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
