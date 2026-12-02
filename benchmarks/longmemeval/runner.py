"""LongMemEval driver; lifecycle owns readiness, snapshots and native commits."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmarks.lifecycle.runner import action as lifecycle_action
from benchmarks.lifecycle.runner import serve

from .adapter import ingest_session
from .dataset import Dataset
from .evaluation import evaluate
from .report import generate
from .scoring import score


def action(state, request, directory, progress):
    dataset = Dataset(directory / "dataset")
    operation = request["action"]
    if operation == "report":
        return generate(directory, provisional=request.get("provisional", True))
    if operation == "score":
        score(directory, dataset, state.cfg.frontier_llm, progress=progress)
        return {"status": "COMPLETE"}
    if operation == "phase":
        progress.update(phase=request["phase"], status=request.get("status", "RUNNING"))
        return {"status": "COMPLETE"}
    if operation == "stop":
        return "STOP"
    history = dataset.get(request["conversation"])
    if operation == "ingest":
        ingest_session(state, history, request["session"], directory, progress)
    elif operation == "evaluate":
        evaluate(state, history, directory, progress)
    else:
        return lifecycle_action(state, request, directory, progress, conversation=history)
    return {"status": "COMPLETE"}


def setup(progress, manifest):
    progress.update(
        expected=manifest["expected_evaluations"],
        expected_ingestion_turns=manifest["expected_ingestion_messages"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("/results"))
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        from benchmarks.lifecycle.infrastructure import assert_isolated
        from benchmarks.lifecycle.observer import install

        cfg = assert_isolated()
        install()
        score(args.directory, Dataset(args.directory / "dataset"), cfg.frontier_llm)
    else:
        serve(args.directory, handler=action, setup=setup)


if __name__ == "__main__":
    main()
