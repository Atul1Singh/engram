"""Prepare, run, resume, score and report isolated LongMemEval_S benchmarks."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import yaml

from benchmarks.lifecycle.__main__ import (
    output,
    provider_preflight,
    rpc,
    track_stage,
    validation,
    verify_runtime_source,
    verify_stack,
)
from benchmarks.lifecycle.infrastructure import (
    ROOT,
    compose,
    dotenv,
    image_names,
    prepare,
    refresh_model_credentials,
    write_private_env,
)
from benchmarks.lifecycle.ledger import append, atomic, digest, recover_offline

from . import OFFICIAL_SCORE_LABEL, SCHEMA_VERSION, SCORE_LABEL, evaluation_methods
from .dataset import DEFAULT_DATA, Dataset, file_hash
from .dataset import prepare as prepare_data
from .report import generate
from .scoring import judge_configuration
from .vendor import verify


@contextmanager
def lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "host.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A controller already owns this benchmark directory") from None
        yield


def source_hashes():
    return {
        str(path.relative_to(ROOT)): file_hash(path)
        for folder in ("engram", "templates", "benchmarks/lifecycle", "benchmarks/longmemeval")
        for path in (ROOT / folder).rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }


def manifest(directory, dataset, selected, profile, config):
    from engram.config import CoreModelConfig, FrontierLlmConfig

    configuration = yaml.safe_load((directory / ".runtime/config.yaml").read_text())
    models = {
        "core_model": CoreModelConfig.model_validate(configuration["core_model"]).model_dump(
            exclude={"api_key"}
        ),
        "frontier_llm": FrontierLlmConfig.model_validate(configuration["frontier_llm"]).model_dump(
            exclude={"api_key"}
        ),
    }
    methods = evaluation_methods(profile)
    judge = judge_configuration(FrontierLlmConfig.model_validate(models["frontier_llm"]), profile).model_dump(
        exclude={"api_key"}
    )
    judge.update(
        label=OFFICIAL_SCORE_LABEL if profile == "focused" else SCORE_LABEL,
        upstream=verify(),
        verdict_policy="upstream_yes_substring",
        retry_attempts=3,
        timeout_seconds=60,
    )
    value = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": "longmemeval_s_cleaned",
        "profile": profile,
        "run_id": directory.name,
        "seed": 0 if profile == "focused" else 42,
        "selected_ids": selected,
        "expected_questions": len(selected),
        "expected_evaluations": len(selected) * len(methods),
        "expected_ingestion_messages": sum(dataset.by_id[i]["messages"] for i in selected),
        "question_groups": dict(Counter(dataset.by_id[i]["group"] for i in selected)),
        "dataset_sha256": dataset.manifest["dataset_sha256"],
        "dataset_revision": dataset.manifest["revision"],
        "dataset_index_sha256": dataset.manifest["index_sha256"],
        "dataset_diagnostics": {
            key: sum(dataset.by_id[i].get("diagnostics", {}).get(key, 0) for i in selected)
            for key in ("duplicate_session_occurrences", "sessions_after_question_date")
        },
        "config_source": str(Path(config).resolve()),
        "config_source_sha256": file_hash(config),
        "config_hash": digest(configuration),
        "source_hashes": source_hashes(),
        "git_sha": output(["git", "rev-parse", "HEAD"]),
        "dirty_worktree": bool(output(["git", "status", "--porcelain"])),
        "images": {
            name: output(["docker", "image", "inspect", name, "--format", "{{.Id}}"])
            for role, name in image_names().items()
            if role != "scoring"
        },
        "judge": judge,
        "model_configuration": models,
        "hardware": {"platform": platform.platform(), "cpu_count": os.cpu_count()},
        "query_clock": "dataset question_date injected into planner; date-prefixed query; operational clock unchanged",
        "cache_policy": "restore and clear disposable caches before every variant",
        "comparison_protocol": {
            "methods": list(methods[1:]),
            "candidates_per_channel": 20,
            "rrf_k": 60,
        },
        "production_services_modified": False,
        "native_prompts_changed": False,
    }
    if (directory / "repair_source.json").exists():
        value["repair_lineage"] = json.loads((directory / "repair_source.json").read_text())
    path = directory / "run_manifest.json"
    if path.exists():
        previous = json.loads(path.read_text())
        keys = (
            "schema_version",
            "profile",
            "selected_ids",
            "dataset_sha256",
            "dataset_revision",
            "dataset_index_sha256",
            "config_source_sha256",
            "config_hash",
            "source_hashes",
            "images",
            "judge",
        )
        if any(previous.get(key) != value[key] for key in keys):
            raise RuntimeError(
                "Cannot resume with changed dataset/source/configuration/image/judge identity"
            )
        return previous
    value["runtime_source"] = verify_runtime_source(value["source_hashes"])
    atomic(path, value)
    return value


def copy_dataset(dataset, selected, directory):
    destination = directory / "dataset"
    destination.mkdir(exist_ok=True)
    catalog = []
    for identity in selected:
        history = dataset.get(identity)  # Verify each indexed source before copying.
        row = dataset.by_id[history.id]
        target = destination / row["file"]
        target.parent.mkdir(exist_ok=True)
        if target.exists() and file_hash(target) != row["sha256"]:
            raise RuntimeError("Run dataset differs from pinned history")
        if not target.exists():
            shutil.copyfile(dataset.directory / row["file"], target)
        catalog.append(row)
    atomic(
        destination / "manifest.json",
        {
            **dataset.manifest,
            "questions": catalog,
            "parent_index_sha256": dataset.manifest["index_sha256"],
            "index_sha256": digest(catalog),
        },
    )


def recover_commands(directory):
    """An old controller's unfinished RPC must not run before writer quiescence."""
    for path in sorted((directory / "commands").glob("*.request.json")):
        reply = path.with_name(path.name.replace(".request.", ".response."))
        if not reply.exists():
            atomic(reply, {"status": "INCOMPLETE", "error": {"type": "InterruptedController"}})
            append(
                directory / "command_recovery.jsonl", {"request": path.name, "status": "ABANDONED"}
            )


def prepare_official_judge_credentials(directory):
    env = {**dotenv(ROOT / ".env"), **dotenv(ROOT / ".env.prod"), **os.environ}
    key = env.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is required for the focused LongMemEval-S judge")
    path = directory / ".runtime" / "credentials.env"
    credentials = dotenv(path)
    if credentials.get("OPENAI_API_KEY") != key:
        write_private_env(path, {**credentials, "OPENAI_API_KEY": key})


def run(profile, directory, config, dataset, *, skip_validation=False):
    directory = Path(directory).resolve()
    with lock(directory):
        project = (
            "engram-lifecycle-longmemeval-"
            + hashlib.sha256(str(directory).encode()).hexdigest()[:12]
        )
        marker = directory / "repair_source.json"
        if marker.exists():
            lineage = json.loads(marker.read_text())
            if lineage["selected_ids"] != dataset.select(profile):
                raise RuntimeError("Repair continuation must preserve the exact question selection")
            project = lineage["project"]
        prepare(directory, config, project, benchmark="longmemeval")
        if profile == "focused":
            prepare_official_judge_credentials(directory)
        selected = dataset.select(profile)
        manifest(directory, dataset, selected, profile, config)
        copy_dataset(dataset, selected, directory)
        services = compose(directory, "ps", "--all", "--format", "json", capture=True, check=False)
        observed = [json.loads(line) for line in services.stdout.splitlines() if line.strip()]
        if any(
            s["Service"] in {"worker", "dispatcher", "driver"}
            and s.get("State") in {"running", "paused"}
            for s in observed
        ):
            raise RuntimeError(
                "Stop the existing private writers/driver before resuming this controller"
            )
        recover_offline(directory)
        recover_offline(directory / "provenance")
        recover_commands(directory)
        if profile == "focused":
            result = compose(
                directory, "run", "--rm", "--no-deps", "driver", "python", "-m",
                "benchmarks.longmemeval.runner", "--judge-preflight", capture=True, check=False,
            )
            (directory / "official_judge_preflight.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                from benchmarks.lifecycle.preflight import ProviderPreflightError, check_provider_access

                check_provider_access(directory)
                raise ProviderPreflightError("OFFICIAL_JUDGE_PREFLIGHT_FAILED")
        compose(directory, "up", "-d", "postgres", "neo4j", "redis", "temporal")
        compose(directory, "run", "--rm", "init")
        provider_preflight(directory)
        (directory / "commands/driver_ready.json").unlink(missing_ok=True)
        compose(directory, "up", "-d", "worker", "dispatcher", "driver")
        failures = []
        try:
            deadline = time.monotonic() + 180
            while not (directory / "commands/driver_ready.json").exists():
                if time.monotonic() > deadline:
                    raise RuntimeError("LongMemEval driver readiness timeout")
                time.sleep(2)
            verify_stack(directory)
            if not skip_validation:
                validation(
                    directory, extra_tests=(
                        "tests/integration/test_longmemeval_ingestion.py",
                        "tests/integration/test_benchmark_repairs.py",
                        "tests/unit/test_benchmark_repairs.py",
                    )
                )
            for identity in selected:
                history = dataset.get(identity)
                checkpoint = directory / "checkpoints" / identity / "completed.json.gz"
                try:
                    if not checkpoint.exists():
                        resume = rpc(directory, "resume_info", conversation=identity)
                        for session in history.sessions:
                            if session in resume["committed_sessions"]:
                                continue
                            compose(
                                directory,
                                "unpause",
                                "worker",
                                "dispatcher",
                                check=False,
                                capture=True,
                            )
                            rpc(directory, "ingest", conversation=identity, session=session)
                            rpc(directory, "wait", conversation=identity, session=session)
                            rpc(directory, "close", conversation=identity, session=session)
                            rpc(directory, "wait", conversation=identity, session=session)
                        rpc(directory, "wait", conversation=identity, session=history.sessions[-1])
                        compose(directory, "pause", "worker", "dispatcher")
                        rpc(
                            directory,
                            "snapshot",
                            conversation=identity,
                            session=history.sessions[-1],
                            final=True,
                        )
                    else:
                        compose(
                            directory, "pause", "worker", "dispatcher", check=False, capture=True
                        )
                    rpc(directory, "evaluate", conversation=identity)
                    # Publish each available verdict while later histories ingest.
                    # score() skips questions that already have a recorded verdict.
                    rpc(directory, "score")
                except Exception as error:
                    from benchmarks.lifecycle.observer import error_info
                    from benchmarks.lifecycle.preflight import check_provider_access

                    failures.append({"conversation": identity, "error": error_info(error)})
                    atomic(directory / "block_failures.json", failures)
                    check_provider_access(directory)
                # Avoid repeatedly expanding every trace while ingestion is running.
                progress_path = directory / "last_report.json"
                previous_report = (
                    json.loads(progress_path.read_text()).get("at", 0)
                    if progress_path.exists()
                    else 0
                )
                if time.time() - previous_report >= 300:
                    rpc(directory, "report", provisional=True)
                    atomic(progress_path, {"at": time.time()})
            rpc(directory, "score")
            result = rpc(directory, "report", provisional=False)
            rpc(directory, "phase", phase="complete", status=result["status"])
            return result
        finally:
            compose(
                directory,
                "kill",
                "-s",
                "SIGKILL",
                "worker",
                "dispatcher",
                check=False,
                capture=True,
            )
            compose(directory, "stop", "driver", check=False, capture=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("prepare-data")
    data.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    data.add_argument("--source", type=Path)
    data.add_argument("--revision")
    data.add_argument("--sha256")
    execute = commands.add_parser("run")
    execute.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    execute.add_argument(
        "--profile", choices=["focused", "pilot", "validation", "full", "pilot-then-full"], default="pilot"
    )
    execute.add_argument("--config", default="config.prod.yaml")
    execute.add_argument("--build", action="store_true")
    execute.add_argument("--skip-validation", action="store_true")
    execute.add_argument("--image-tag", default="longmemeval-v1")
    execute.add_argument("--run-dir", type=Path, required=True)
    for name in ("score", "report"):
        command = commands.add_parser(name)
        command.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare-data":
        result = prepare_data(
            args.data_dir, source=args.source, revision=args.revision, expected_sha256=args.sha256
        )
        print(json.dumps({key: value for key, value in result.items() if key != "questions"}))
        return
    if args.command == "report":
        with lock(args.run_dir):
            print(json.dumps(generate(args.run_dir)))
        return
    if args.command == "score":
        with lock(args.run_dir):
            meta = json.loads((args.run_dir / "run_manifest.json").read_text())
            if meta["source_hashes"] != source_hashes():
                raise RuntimeError("Cannot score with changed source identity")
            refresh_model_credentials(args.run_dir / ".runtime", meta["config_source"])
            if meta.get("profile") == "focused":
                prepare_official_judge_credentials(args.run_dir)
            compose(
                args.run_dir,
                "run",
                "--rm",
                "--no-deps",
                "driver",
                "python",
                "-m",
                "benchmarks.longmemeval.runner",
                "--score",
            )
            print(json.dumps(generate(args.run_dir)))
        return
    dataset = Dataset(args.data_dir)
    os.environ["LOCOMO_IMAGE_TAG"] = args.image_tag
    if args.build:
        images = image_names()
        track_stage(args.run_dir, "build", "RUNNING")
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
        track_stage(args.run_dir, "build", "COMPLETE")
    profiles = (
        ["pilot", "validation", "full"] if args.profile == "pilot-then-full" else [args.profile]
    )
    for profile in profiles:
        directory = args.run_dir / profile if len(profiles) > 1 else args.run_dir
        track_stage(args.run_dir, profile, "RUNNING")
        result = run(profile, directory, args.config, dataset, skip_validation=args.skip_validation)
        track_stage(args.run_dir, profile, result["status"])
        print(json.dumps(result), flush=True)
        if result["status"] not in {"COMPLETE", "COMPLETE_WITH_ERRORS"}:
            raise SystemExit(2)
        compose(directory, "stop", "postgres", "neo4j", "redis", "temporal", capture=True)


if __name__ == "__main__":
    main()
