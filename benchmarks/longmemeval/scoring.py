"""Resumable custom-judge scoring with unchanged upstream prompts."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from benchmarks.lifecycle.ledger import append, append_trace, atomic, read
from benchmarks.lifecycle.observer import (
    Trace,
    capture,
    error_info,
    instrument_provider,
    summarize_usage,
)

from . import SCORE_LABEL
from .vendor import prompt_builder, verify


class Judge:
    def __init__(self, cfg):
        from openai import OpenAI

        from engram.models.providers import build_frontier_provider

        # Resolve provider aliases and compatibility configuration exactly as Engram does.
        provider = build_frontier_provider(cfg)
        self.cfg = provider.cfg
        client = provider._client
        self._client = OpenAI(
            api_key=client.api_key, base_url=client.base_url, max_retries=0, timeout=60
        )
        client.close()
        instrument_provider(self, "judge")

    def complete(self, *, user_prompt):
        from engram.models.providers.openai_compat import opencode_headers

        kwargs = {"model": self.cfg.model_path, "temperature": self.cfg.temperature}
        headers = opencode_headers(self.cfg.api_base)
        if headers:
            kwargs["extra_headers"] = headers
        if self.cfg.provider == "openai_responses":
            kwargs.update(input=user_prompt, max_output_tokens=self.cfg.max_tokens)
            if self.cfg.reasoning_effort:
                kwargs["reasoning"] = {"effort": self.cfg.reasoning_effort}
            response = self._client.responses.create(**kwargs)
            text = response.output_text
        else:
            kwargs.update(
                messages=[{"role": "user", "content": user_prompt}], max_tokens=self.cfg.max_tokens
            )
            response = self._client.chat.completions.create(**kwargs)
            text = response.choices[0].message.content
        if not text or not text.strip():
            raise ValueError("Judge returned no visible verdict")
        return text.strip()

    def close(self):
        self._client.close()


def judge_configuration(frontier, profile):
    if profile != "focused":
        return frontier
    from engram.config import FrontierLlmConfig

    return FrontierLlmConfig(
        provider="openai",
        model_path="gpt-4o-2024-08-06",
        api_base="https://api.openai.com/v1",
        api_key=os.environ.get("OPENAI_API_KEY"),
        temperature=0,
        max_tokens=10,
        reasoning_effort=None,
    )


def verify_official_judge(directory, frontier):
    from benchmarks.lifecycle.preflight import check_provider_access

    trace = Trace(f"official-judge-preflight:{uuid.uuid4().hex}", component="provider_preflight")
    result = {"status": "FAILED", "model": "gpt-4o-2024-08-06"}
    prompt = prompt_builder()(
        "single-session-user", "What color is the folder?", "Orange", "Orange"
    )
    with capture(trace):
        try:
            judge = Judge(judge_configuration(frontier, "focused"))
            try:
                verdict = judge.complete(user_prompt=prompt)
            finally:
                judge.close()
            if "yes" in verdict.lower():
                result["status"] = "PASSED"
        except Exception as error:
            result["error"] = error_info(error)
    result.update(usage=summarize_usage(trace.calls), trace=append_trace(directory, trace))
    atomic(Path(directory) / "official_judge_preflight.json", result)
    if result["status"] != "PASSED":
        check_provider_access(directory)
        raise RuntimeError("Official LongMemEval-S judge preflight failed")


def score(directory, dataset, cfg, *, progress=None, judge=None):
    directory = Path(directory)
    meta = json.loads((directory / "run_manifest.json").read_text())
    builder = prompt_builder()
    if meta["judge"]["upstream"] != verify():
        raise RuntimeError("Judge prompt identity changed")
    rows = [r for r in read(directory / "result_rows.jsonl") if r["method"] == "native"]
    completed = {r["question_id"] for r in read(directory / "scores.jsonl")}
    # This interoperability export contains only genuine model outputs, never error strings.
    hypotheses = [
        dict(question_id=r["question_id"], hypothesis=r["prediction"])
        for r in rows
        if r["status"] == "COMPLETE"
    ]
    temporary = directory / "hypotheses.jsonl.tmp"
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in hypotheses))
    temporary.replace(directory / "hypotheses.jsonl")
    owned = judge is None
    judge = judge or Judge(judge_configuration(cfg, meta.get("profile")))
    try:
        if owned and any(
            meta["judge"].get(key) != value
            for key, value in judge.cfg.model_dump(exclude={"api_key"}).items()
        ):
            raise RuntimeError("Configured judge differs from pinned run policy")
        for row in rows:
            if row["question_id"] in completed or row["status"] != "COMPLETE":
                continue
            from benchmarks.lifecycle.preflight import check_provider_access

            check_provider_access(directory)
            history = dataset.get(row["conversation_id"])
            raw = history.raw
            prompt = builder(
                raw["question_type"],
                raw["question"],
                raw["answer"],
                row["prediction"],
                abstention=history.abstention,
            )
            trace = Trace(
                f"judge:{row['question_id']}:{uuid.uuid4().hex}",
                component="judge",
                evaluation_id=row["evaluation_id"],
                qa_id=row["question_id"],
                stage="JUDGE",
            )
            verdict, error = None, None
            with capture(trace):
                for attempt in range(3):
                    try:
                        verdict = judge.complete(user_prompt=prompt)
                        break
                    except Exception as failure:
                        error = error_info(failure)
                        trace.emit("judge_error", error=error)
                        status = getattr(failure, "status_code", None)
                        if status in {401, 403}:
                            raise
                        if attempt == 2 or (status is not None and status != 429 and status < 500):
                            break
                        time.sleep(2**attempt)
            archived = append_trace(directory, trace)
            record = {
                "question_id": row["question_id"],
                "trace_id": trace.identity,
                "trace_archive": archived["trace_archive"],
                "trace_archive_sha256": archived["trace_archive_sha256"],
                "status": "COMPLETE" if verdict is not None else "FAILED",
                "raw_verdict": verdict,
                "label": "yes" in verdict.lower() if verdict is not None else None,
                "score_label": meta["judge"].get("label", SCORE_LABEL),
                "usage": summarize_usage(trace.calls),
                "error": error if verdict is None else None,
            }
            append(directory / "judge_attempts.jsonl", record)
            if verdict is not None:
                append(directory / "scores.jsonl", record)
            if progress:
                progress.update(phase="scoring", current_question=row["question_id"])
    finally:
        if owned:
            judge.close()
    atomic(directory / "judge_policy.json", meta["judge"])
