"""Versioned repair continuation on the pilot's private stores and Temporal namespace.

Original reports/checkpoints stay immutable. New answers use the repaired engine,
with explicit native reprocessing for pinned old extraction policies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from functools import cache
from pathlib import Path

from benchmarks.lifecycle.activities import collect
from benchmarks.lifecycle.adapter import readiness, use_tenant
from benchmarks.lifecycle.infrastructure import (
    ROOT,
    compose,
    dotenv,
    image_names,
    write_private_env,
)
from benchmarks.lifecycle.ledger import append, atomic, read
from benchmarks.lifecycle.snapshot import fingerprint, save


@cache
def inherited_runs(directory):
    path = directory / "inherited_dispatches.json"
    if not path.exists():
        return set()
    marker = json.loads((directory / "repair_source.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != marker["inherited_dispatches_sha256"]:
        raise RuntimeError("Inherited canonical ledger proof changed")
    return {(row["workflow_id"], row["workflow_run_id"]) for row in json.loads(path.read_text())}


def generations(store, tid):
    rows = (
        store.get_conn()
        .execute(
            "SELECT root_event_id,event_id,policy,state,created_at FROM ingest_reprocessings WHERE tenant_id=? "
            "ORDER BY created_at,(event_id<>root_event_id),event_id",
            (tid,),
        )
        .fetchall()
    )
    families = {}
    for row in rows:
        families.setdefault(row["root_event_id"], []).append(row)
    superseded = {r["event_id"] for family in families.values() for r in family[:-1]}
    return families, superseded


def prepare_history(state, history, directory):
    from engram.ingest.policy import processing_policy
    from engram.ingest.reprocessing import request_reprocessing

    tid = use_tenant(state, history.id)
    store = state.control_plane
    policy = processing_policy(state.cfg)["fingerprint"]
    families, excluded = generations(store, tid)
    failed = (
        store.get_conn()
        .execute(
            "SELECT event_id,payload,error_message FROM events WHERE tenant_id=? AND event_type='INGEST' AND status='FAILED'",
            (tid,),
        )
        .fetchall()
    )
    for event in failed:
        if event["event_id"] in excluded:
            continue
        payload = (
            json.loads(event["payload"]) if isinstance(event["payload"], str) else event["payload"]
        )
        root = (payload.get("_reprocess") or {}).get("root_event_id") or event["event_id"]
        attempts = sum(row["policy"] == policy for row in families.get(root, []))
        if attempts >= 2:
            continue
        try:
            child = request_reprocessing(
                state,
                event["event_id"],
                tenant_id=tid,
                request_key=f"longmem-repair:{policy}:{attempts + 1}",
                reason="Explicit source-grounding repair under the versioned benchmark engine",
            )
        except ValueError as error:
            if "running" in str(error) or "terminal bookkeeping" in str(error):
                continue
            raise
        append(
            directory / "repair_events.jsonl",
            {
                "root_event_id": root,
                "event_id": child["event_id"],
                "tenant_id": tid,
                "policy": policy,
                "previous_error_type": (event.get("error_message") or "").split(":", 1)[0],
            },
        )
    tasks = (
        store.get_conn()
        .execute(
            "SELECT task_id FROM consolidation_tasks WHERE tenant_id=? AND status='FAILED' "
            "AND task_type IN ('CONSOLIDATE_OVERVIEW','PROPAGATE_OVERVIEW','REGENERATE_MANIFEST')",
            (tid,),
        )
        .fetchall()
    )
    attempted_tasks = [row["task_id"] for row in read(directory / "repair_tasks.jsonl")]
    for task in tasks:
        if attempted_tasks.count(task["task_id"]) >= 2:
            continue
        if store.retry_consolidation_task(task["task_id"], tenant_id=tid):
            append(directory / "repair_tasks.jsonl", {"task_id": task["task_id"], "tenant_id": tid})
    # Canonical repair emits native outbox work; no derived row is marked complete here.
    state.memory_repository.repair_projection_dispatches(tenant_id=tid, limit=200)
    return sorted(generations(store, tid)[1])


def wait(state, history, request, directory, progress):
    tid = use_tenant(state, history.id)
    deadline = time.monotonic() + request.get("timeout", 1800)
    while True:
        from benchmarks.lifecycle.preflight import check_provider_access

        check_provider_access(directory)
        excluded = prepare_history(state, history, directory)
        status = readiness(state, tid, superseded_event_ids=excluded)
        if status["ready"]:
            temporal = collect(
                state,
                tid,
                directory,
                superseded_event_ids=excluded,
                inherited_completed_runs=inherited_runs(directory),
            )
            status["temporal_workflows"] = temporal
            status["ready"] = temporal["ready"]
            status["fatal"] = temporal["fatal"]
        atomic(directory / "readiness.json", status)
        progress.update(
            status="RUNNING",
            phase="readiness",
            conversation=history.id,
            checkpoint=request["session"],
            backlog=status,
        )
        if status["ready"]:
            before = fingerprint(state, tid)
            time.sleep(2)
            if (
                readiness(state, tid, superseded_event_ids=excluded)["ready"]
                and fingerprint(state, tid) == before
            ):
                return status
        active = any(
            count
            for section in ("events", "dispatches", "tasks")
            for name, count in status[section].items()
            if name in {"PENDING", "RECEIVED", "PROCESSING", "STARTED", "DISPATCHING"}
        )
        if (status["fatal"] and not active) or time.monotonic() > deadline:
            save(
                state,
                tid,
                directory / "diagnostics" / history.id / "incomplete.json.gz",
                conversation_id=history.id,
                cutoff=request["session"],
                final=False,
                readiness=status,
                verified=False,
            )
            raise RuntimeError("Repaired ingestion/projection did not reach verified readiness")
        time.sleep(2)


def initialize(source, directory, tag):
    source, directory = Path(source).resolve(), Path(directory).resolve()
    if source == directory:
        raise ValueError("Repair results require a separate directory")
    original = json.loads((source / "run_manifest.json").read_text())
    if (directory / "repair_source.json").exists():
        marker = json.loads((directory / "repair_source.json").read_text())
        if (
            marker["source_manifest_sha256"]
            != hashlib.sha256((source / "run_manifest.json").read_bytes()).hexdigest()
        ):
            raise ValueError("Repair source changed")
        return marker
    services = compose(source, "ps", "--all", "--format", "json", capture=True)
    if any(
        json.loads(line).get("Service") in {"driver", "worker", "dispatcher"}
        and json.loads(line).get("State") in {"running", "paused"}
        for line in services.stdout.splitlines()
        if line.strip()
    ):
        raise RuntimeError(
            "Stop the original private writers before creating a repair continuation"
        )
    runtime = directory / ".runtime"
    runtime.mkdir(parents=True, mode=0o700)
    for name in ("config.yaml", "credentials.env"):
        shutil.copy2(source / ".runtime" / name, runtime / name)
        (runtime / name).chmod(0o600)
    env = dotenv(source / ".runtime/compose.env")
    images = image_names(tag)
    env.update(
        LOCOMO_IMAGE=images["benchmark"],
        LOCOMO_SCORING_IMAGE=images["scoring"],
        LOCOMO_RUNTIME_DIR=str(runtime),
        LOCOMO_RUN_DIR=str(directory),
    )
    write_private_env(runtime / "compose.env", env)
    shutil.copytree(source / "provenance", directory / "provenance")
    baseline = source
    ancestry = []
    while True:
        ancestry.append(baseline)
        pointer = baseline / "repair_source.json"
        if not pointer.exists():
            break
        baseline = Path(json.loads(pointer.read_text())["source_directory"])
        if baseline in ancestry:
            raise ValueError("Cyclic repair lineage")
    cutoff = json.loads((baseline / "progress.json").read_text())["updated_at"]
    # Capture only pre-repair terminal ledger entries. Missing fresh histories
    # never qualify for this continuation-only path.
    script = """import json,psycopg
from pathlib import Path
from psycopg.rows import dict_row
from benchmarks.lifecycle.infrastructure import assert_isolated
from benchmarks.lifecycle.adapter import tenant_id
cfg=assert_isolated()
meta=json.loads(Path('/results/run_manifest.json').read_text())
with psycopg.connect(cfg.event_ledger.dsn,row_factory=dict_row) as conn:
 rows=conn.execute("SELECT workflow_id,workflow_run_id,tenant_id FROM workflow_dispatches WHERE tenant_id=ANY(%s) AND status='COMPLETE' AND updated_at<=%s::timestamptz AND workflow_id IS NOT NULL AND workflow_run_id IS NOT NULL",([tenant_id(i) for i in meta['selected_ids']],CUTOFF)).fetchall()
print(json.dumps(rows))
""".replace("CUTOFF", repr(cutoff))
    result = compose(
        source, "run", "--rm", "--no-deps", "driver", "python", "-c", script, capture=True
    )
    completed = json.loads(result.stdout)
    atomic(directory / "inherited_dispatches.json", completed)
    histories = {}
    for ancestor in reversed(ancestry):
        path = ancestor / "temporal_history_trace.jsonl"
        for row in read(path):
            histories[(row["workflow_id"], row.get("workflow_run_id"))] = row
    if histories:
        with (directory / "temporal_history_trace.jsonl").open("w") as stream:
            for row in histories.values():
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    marker = {
        "source_directory": str(source),
        "source_manifest_sha256": hashlib.sha256(
            (source / "run_manifest.json").read_bytes()
        ).hexdigest(),
        "source_git_sha": original["git_sha"],
        "project": env["LOCOMO_PROJECT"],
        "selected_ids": original["selected_ids"],
        "profile": original["profile"],
        "inherited_dispatches_sha256": hashlib.sha256(
            (directory / "inherited_dispatches.json").read_bytes()
        ).hexdigest(),
        "inherited_completed_before": cutoff,
        "historical_verification": "Pre-repair COMPLETE canonical ledger plus current SQL/Neo4j revision verification; expired Temporal timing explicitly unavailable. Fresh workflows require exact Temporal run verification.",
        "data_policy": "reuse private canonical stores and exact Temporal namespace; explicit source reprocessing; reevaluate every question",
        "prior_usage": json.loads((source / "summary.json").read_text()).get("usage"),
    }
    atomic(directory / "repair_source.json", marker)
    shutil.copy2(source / "isolation_manifest.json", directory / "isolation_manifest.json")
    return marker


def main():
    import os
    import subprocess

    from .__main__ import run
    from .dataset import DEFAULT_DATA, Dataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--image-tag", required=True)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    os.environ["LOCOMO_IMAGE_TAG"] = args.image_tag
    marker = initialize(args.source, args.run_dir, args.image_tag)
    if args.build:
        images = image_names()
        subprocess.run(
            ["docker", "build", "-t", images["native"], "-f", "Dockerfile", "."],
            cwd=ROOT,
            check=True,
        )
        subprocess.run(
            [
                "docker",
                "build",
                "--target",
                "benchmark",
                "-t",
                images["benchmark"],
                "--build-arg",
                "BASE_IMAGE=" + images["native"],
                "-f",
                "benchmarks/lifecycle/Dockerfile",
                "benchmarks",
            ],
            cwd=ROOT,
            check=True,
        )
    result = run(marker["profile"], args.run_dir, "config.prod.yaml", Dataset(DEFAULT_DATA))
    print(json.dumps(result), flush=True)
    if result["status"] not in {"COMPLETE", "COMPLETE_WITH_ERRORS"}:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
