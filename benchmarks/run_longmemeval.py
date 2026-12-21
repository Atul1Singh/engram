"""Replay official LongMemEval-S histories through Engram and grade the answers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import httpx

from engram.api.schemas import MAX_CONTENT_LENGTH

from .engram_client import EngramClient, EngramError

DATA_DIR = Path("data/longmemeval")
JUDGE = "gpt-4o"
JUDGE_SNAPSHOT = "gpt-4o-2024-08-06"
QUESTION_COUNT = 500


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as data:
        for chunk in iter(lambda: data.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def batches(items: list[int], size: int):
    for offset in range(0, len(items), size):
        yield items[offset:offset + size]


def write_json(path: Path, value) -> None:
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    part.replace(path)


def load_dataset(path: Path) -> list[dict]:
    samples = json.loads(path.read_bytes())
    if len(samples) != QUESTION_COUNT or len({s["question_id"] for s in samples}) != QUESTION_COUNT:
        raise ValueError("Expected the 500 unique questions in cleaned LongMemEval-S")
    for sample in samples:
        if not (
            len(sample["haystack_sessions"])
            == len(sample["haystack_dates"])
            == len(sample["haystack_session_ids"])
        ):
            raise ValueError(f"Misaligned history for {sample['question_id']}")
    return samples


def session_pairs(turns: list[dict], date: str):
    prefix = f"[Session date: {date}]\n"
    limit = MAX_CONTENT_LENGTH - len(prefix)
    user = ""
    for turn in turns:
        role, content = turn["role"], turn["content"]
        if role not in ("user", "assistant"):
            raise ValueError(f"Unexpected turn role: {role}")
        for start in range(0, len(content) or 1, limit):
            text = prefix + content[start:start + limit]
            if role == "user":
                if user:
                    yield user, ""
                user = text
            else:
                yield user, text
                user = ""
    if user:
        yield user, ""


def turn_pairs(sample: dict):
    """Keep chronology, roles and full text while satisfying Engram's pair API."""
    history = enumerate(zip(sample["haystack_dates"], sample["haystack_sessions"], strict=True))
    chronological = sorted(history, key=lambda item: datetime.strptime(
        item[1][0], "%Y/%m/%d (%a) %H:%M",
    ))
    for session, (date, turns) in chronological:
        for first, (user, assistant) in enumerate(session_pairs(turns, date)):
            yield {
                "session_id": f"s{session:03d}",
                "user_content": user,
                "assistant_content": assistant,
                "user_timestamp": date if user else None,
                "assistant_timestamp": date if assistant else None,
                "user_turn_idx": 2 * first,
                "assistant_turn_idx": 2 * first + 1,
                "source": "longmemeval",
            }


def wait_for_event(client: EngramClient, event_id: str, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        event = client.get_event(event_id)
        status, projection = event["status"], event["projection_status"]
        if status == "GATED_SKIP":
            return status
        if status == "COMPLETE" and projection == "INDEXED":
            return status
        if status == "FAILED" or projection == "FAILED":
            raise EngramError(f"{event_id}: event={status}, projection={projection}")
        time.sleep(1)
    raise EngramError(f"{event_id}: timed out waiting for indexing")


def wait_for_consolidation(client: EngramClient, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        statuses = client.consolidation_status()["by_status"]
        if statuses.get("FAILED") or statuses.get("DEAD"):
            raise EngramError(f"Consolidation failures: {statuses}")
        if not (statuses.get("PENDING") or statuses.get("PROCESSING")):
            return
        time.sleep(2)
    raise EngramError("Timed out waiting for consolidation")


def score_block(out: Path, evaluator: Path, rows: list[tuple[Path, dict]]) -> bool:
    pending = [(path, row) for path, row in rows if "correct" not in row]
    if not pending:
        return True
    hypotheses = out / "judge-input.jsonl"
    hypotheses.write_text(
        "".join(json.dumps({"question_id": r["question_id"], "hypothesis": r["hypothesis"]}) + "\n"
                for _, r in pending),
        encoding="utf-8",
    )
    labels = Path(f"{hypotheses}.eval-results-{JUDGE}")
    labels.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "OPENAI_BASE_URL"}
    try:
        with (out / "judge.log").open("a", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, "-u", str(evaluator), JUDGE, str(hypotheses),
                 str(out / "references.json")],
                env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900,
            )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        print("Judge did not finish. See judge.log for details.", file=sys.stderr)

    grades = {}
    if labels.exists():
        for line in labels.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue  # An interrupted evaluator can leave its last line incomplete.
            grade = entry["autoeval_label"]
            if grade["model"] != JUDGE_SNAPSHOT or type(grade["label"]) is not bool:
                raise ValueError("Unexpected judge model or label in official evaluator output")
            grades[entry["question_id"]] = grade["label"]

    for path, row in pending:
        if row["question_id"] in grades:
            row["correct"] = grades[row["question_id"]]
            row.pop("error", None)
        else:
            row["error"] = {"stage": "judge", "detail": "No grade returned; see judge.log"}
        write_json(path, row)
    return all("correct" in row for _, row in pending)


def replay(
    path: Path, sample: dict, tenant_id: str, base_url: str, admin_key: str, timeout: float,
) -> dict:
    row = json.loads(path.read_bytes()) if path.exists() else {
        "question_id": sample["question_id"],
        "question_type": sample["question_type"],
        "abstention": sample["question_id"].endswith("_abs"),
        "tenant_id": tenant_id,
        "events": [],
    }
    if "hypothesis" in row:
        return row
    stage = "tenant"
    row.pop("error", None)
    try:
        with EngramClient.create_tenant(
            base_url=base_url, admin_key=admin_key, tenant_id=tenant_id,
        ) as client:
            stage = "ingest"
            for index, pair in enumerate(turn_pairs(sample)):
                if index < len(row["events"]):
                    event = row["events"][index]
                    if "status" in event:
                        continue
                    if client.get_event(event["id"])["status"] == "FAILED":
                        client.retry_event(event["id"])
                else:
                    pair["session_id"] = f"{tenant_id}-{pair['session_id']}"
                    result = client.ingest_pair(**pair)
                    event = {"id": result["event_id"], "accepted_at": time.time()}
                    row["events"].append(event)
                    write_json(path, row)
                event["status"] = wait_for_event(client, event["id"], timeout)
                event["seconds"] = round(time.time() - event["accepted_at"], 3)
                write_json(path, row)

            stage = "consolidation"
            started = time.monotonic()
            wait_for_consolidation(client, timeout)
            row["consolidation_seconds"] = round(time.monotonic() - started, 3)
            stage = "query"
            started = time.monotonic()
            result = client.query(f"[Question date: {sample['question_date']}]\n{sample['question']}")
            metadata = result.get("retrieval_metadata") or {}
            stop_reason = metadata.get("stop_reason") or ""
            if stop_reason.endswith("-unavailable"):
                raise EngramError(f"Engram could not answer: {stop_reason}")
            if not result.get("answer", "").strip():
                raise EngramError("Engram returned an empty answer")
            row.update(
                hypothesis=result["answer"],
                retrieval_metadata=metadata,
                query_seconds=round(time.monotonic() - started, 3),
            )
    except (EngramError, httpx.HTTPError) as exc:
        row["error"] = {"stage": stage, "detail": str(exc)}
    write_json(path, row)
    return row


def verify_isolation(base_url: str, admin_key: str, run_id: str) -> None:
    def create(suffix: str) -> EngramClient:
        return EngramClient.create_tenant(
            base_url=base_url, admin_key=admin_key, tenant_id=f"{run_id}-isolation-{suffix}",
        )

    with create("a") as owner, create("b") as other:
        result = owner.ingest_pair(
            session_id=f"{owner.tenant_id}-probe", user_content="My benchmark marker is cedar.",
            assistant_content="Understood.", user_turn_idx=0, assistant_turn_idx=1,
            source="longmemeval-probe",
        )
        event_id = result["event_id"]
        owner.get_event(event_id)
        try:
            other.get_event(event_id)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return
            raise
        raise EngramError("A tenant could read another tenant's event")


def latency(values) -> dict:
    values = sorted(values)
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "p50_seconds": values[math.ceil(len(values) * 0.50) - 1],
        "p95_seconds": values[math.ceil(len(values) * 0.95) - 1],
    }


def summarize(out: Path, manifest: dict) -> dict:
    rows = [json.loads(p.read_bytes()) for p in sorted((out / "cases").glob("*.json"))]
    predictions = [r for r in rows if "hypothesis" in r]
    graded = [r for r in predictions if "correct" in r]
    events = [event for r in rows for event in r["events"]]

    def accuracy(items: list[dict]) -> dict:
        correct = sum(r["correct"] for r in items)
        return {"graded": len(items), "correct": correct,
                "accuracy": correct / len(items) if items else None}

    summary = {
        "expected": manifest["expected"],
        "attempted": len(rows),
        "predictions": len(predictions),
        "full_benchmark": len(predictions) == len(graded) == manifest["expected"],
        "overall_among_graded": accuracy(graded),
        "by_type": {kind: accuracy([r for r in graded if r["question_type"] == kind])
                    for kind in manifest["question_types"]},
        "abstention": accuracy([r for r in graded if r["abstention"]]),
        "ingest_status": Counter(e.get("status", "UNFINISHED") for e in events),
        "errors_by_stage": Counter(r["error"]["stage"] for r in rows if "error" in r),
        "retrieval_depth": Counter(r["retrieval_metadata"].get("cascade_depth_reached", "unknown")
                                   for r in predictions),
        "ingest_latency": latency(e["seconds"] for e in events if "seconds" in e),
        "query_latency": latency(r["query_seconds"] for r in predictions),
    }
    write_json(out / "summary.json", summary)
    (out / "rows.jsonl").write_text(
        "".join(json.dumps({k: v for k, v in r.items() if k != "events"}, ensure_ascii=False) + "\n"
                for r in rows),
        encoding="utf-8",
    )
    return summary


def run(args: argparse.Namespace) -> int:
    if not args.predict_only and not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY for the official LongMemEval judge")
    if not args.predict_only and not args.evaluator.is_file():
        raise ValueError(f"Official LongMemEval evaluator missing: {args.evaluator}")
    admin_key = os.environ["ENGRAM_ADMIN_KEY"]
    samples = load_dataset(args.data)
    with httpx.Client(base_url=args.base_url, timeout=15) as client:
        client.get("/readyz").raise_for_status()
        response = client.get("/api/v1/config", headers={
            "Authorization": f"Bearer {os.environ['ENGRAM_API_KEY']}",
        })
        response.raise_for_status()
        config = response.json()
    options = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dataset_sha256": sha256(args.data),
        "evaluator_sha256": sha256(args.evaluator) if args.evaluator.is_file() else None,
        "base_url": args.base_url,
        "config": config,
        "judge": JUDGE_SNAPSHOT,
        "expected": len(samples),
        "question_types": sorted({s["question_type"] for s in samples}),
    }
    out = args.out
    cases = out / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "run.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_bytes())
        if any(manifest[key] != value for key, value in options.items()):
            raise ValueError("Run configuration changed. Use a new output directory.")
    else:
        manifest = {**options, "run_id": f"lme-{uuid4().hex[:16]}",
                    "started_at": datetime.now(timezone.utc).isoformat()}
        write_json(manifest_path, manifest)
    write_json(out / "references.json", [
        {k: s[k] for k in ("question_id", "question_type", "question", "answer")} for s in samples
    ])
    preflight = [next(i for i, s in enumerate(samples) if s["question_id"].endswith("_abs") == abstains)
                 for abstains in (False, True)]

    def run_case(index: int) -> tuple[Path, dict]:
        path = cases / f"{index:04d}.json"
        row = replay(path, samples[index], f"{manifest['run_id']}-{index:04d}",
                     args.base_url, admin_key, args.wait_timeout)
        state = "answered" if "hypothesis" in row else row["error"]
        print(f"{row['question_id']}: {state}", flush=True)
        return path, row

    try:
        if not manifest.get("isolation_verified"):
            verify_isolation(args.base_url, admin_key, manifest["run_id"])
            manifest["isolation_verified"] = True
            write_json(manifest_path, manifest)
        remaining = [i for i in range(len(samples)) if i not in preflight]
        blocks = [preflight] if args.preflight_only else [preflight, *batches(remaining, 24)]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for block in blocks:
                predictions = []
                for group in batches(block, args.workers):
                    current = list(pool.map(run_case, group))
                    predictions.extend((p, r) for p, r in current if "hypothesis" in r)
                    if any("hypothesis" not in r for _, r in current):
                        break
                if not args.predict_only and not score_block(out, args.evaluator, predictions):
                    return 1
                if len(predictions) != len(block):
                    return 1
    finally:
        summary = summarize(out, manifest)
        print(f"Coverage: {summary['predictions']}/{summary['expected']} predictions, "
              f"{summary['overall_among_graded']['graded']}/{summary['expected']} grades")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR / "longmemeval_s_cleaned.json")
    parser.add_argument("--evaluator", type=Path, default=DATA_DIR / "evaluate_qa.py")
    parser.add_argument("--base-url", default=os.environ.get("ENGRAM_BASE_URL", "http://127.0.0.1:58000"))
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/longmemeval"))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--wait-timeout", type=float, default=900)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    try:
        return run(args)
    except (ValueError, KeyError, OSError, EngramError, httpx.HTTPError) as exc:
        print(f"LongMemEval: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
