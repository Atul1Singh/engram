import asyncio
from types import SimpleNamespace

import pytest
from temporalio.api.history.v1 import History
from temporalio.client import Client

from benchmarks.lifecycle import activities
from benchmarks.lifecycle.ledger import append


def row(run="new"):
    return dict(tenant_id="one", workflow_id="workflow", workflow_run_id=run,
                workflow_type="INGEST", aggregate_id="event", generation=1)


def state():
    return SimpleNamespace(cfg=SimpleNamespace(event_ledger=SimpleNamespace(dsn="isolated"),
                                               temporal=SimpleNamespace(address="private", namespace="private")))


def connection(monkeypatch, rows):
    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def execute(self, *args):
            return SimpleNamespace(fetchall=lambda: rows)
    monkeypatch.setattr(activities.psycopg, "connect", lambda *a, **k: Connection())


def test_old_terminal_history_cannot_satisfy_another_run(tmp_path, monkeypatch):
    append(tmp_path / "temporal_history_trace.jsonl", {**row("old"), "workflow_status": "COMPLETED", "activities": []})
    connection(monkeypatch, [row()])
    async def fetch(config, rows):
        assert rows[0]["workflow_run_id"] == "new"
        return [{**rows[0], "workflow_status": "RUNNING", "activities": []}]
    monkeypatch.setattr(activities, "fetch", fetch)
    result = activities.collect(state(), "one", tmp_path)
    assert not result["ready"] and not result["fatal"]
    assert result["workflow_runs"][0]["workflow_run_id"] == "new"


def test_missing_database_run_id_fails_closed(tmp_path, monkeypatch):
    connection(monkeypatch, [row(None)])
    result = activities.collect(state(), "one", tmp_path)
    assert not result["ready"] and result["fatal"]
    assert result["missing_run_ids"] == ["workflow"]


@pytest.mark.parametrize("actual_run", ["new", "different"])
def test_fetch_uses_bound_handle_and_verifies_description(monkeypatch, actual_run):
    handles = []
    async def describe():
        return SimpleNamespace(run_id=actual_run, status=SimpleNamespace(name="COMPLETED"))
    async def history():
        return History()
    def handle(workflow_id, *, run_id):
        handles.append((workflow_id, run_id))
        return SimpleNamespace(describe=describe, fetch_history=history)
    async def connect(*args, **kwargs):
        return SimpleNamespace(get_workflow_handle=handle)
    monkeypatch.setattr(Client, "connect", connect)
    if actual_run == "different":
        with pytest.raises(RuntimeError, match="does not match"):
            asyncio.run(activities.fetch(state().cfg.temporal, [row()]))
    else:
        result = asyncio.run(activities.fetch(state().cfg.temporal, [row()]))
        assert result[0]["workflow_status"] == "COMPLETED"
    assert handles == [("workflow", "new")]
