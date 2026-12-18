"""Real canonical-store coverage for overview partitioning and durable task retries."""

from types import SimpleNamespace

from engram import tokens
from engram.config import ConsolidationConfig
from engram.consolidation.canonical import consolidate_overview
from engram.storage.memory_repository import MemoryRepository
from tests.postgres_support import PostgresTestStore


def test_overview_partitions_inputs_and_paginates_without_losing_sources():
    store = PostgresTestStore()
    repo = MemoryRepository(store)
    repo.ensure_schema()
    tenant = "repair-overview"
    try:
        parent = repo.create_memory(
            memory_type="COLLECTION", canonical_name="People", tenant_id=tenant
        )
        children, claims = [], []
        for index in range(5):
            child = repo.create_memory(
                memory_type="ENTITY", canonical_name=f"Person {index}", tenant_id=tenant
            )
            repo.add_hierarchy(parent_id=parent.id, child_id=child.id, tenant_id=tenant)
            repo.append_version(child.id, body="source text " * 80, tenant_id=tenant)
            claims.append(
                repo.add_claim(
                    subject_id=child.id,
                    predicate="HAS_ROLE",
                    object_value="Engineer " + "word " * 60,
                    object_type="TEXT",
                    tenant_id=tenant,
                )
            )
            children.append(child)
        cfg = ConsolidationConfig(
            quality_mode="enforce", overview_max_children=2, overview_input_tokens=800
        )
        calls = []

        class Core:
            def complete(self, **kwargs):
                prompt = kwargs["system_prompt"]
                assert tokens.count_tokens(prompt) <= cfg.overview_input_tokens
                calls.append(prompt)
                return SimpleNamespace(
                    output={
                        "overview": "",
                        "claim_ids": [str(c.id) for c in claims if str(c.id) in prompt],
                    },
                    raw_text="",
                )

        consolidate_overview(
            node_id=str(parent.id), repository=repo, core=Core(), cfg=cfg, tenant_id=tenant
        )
        overview = repo.get_overview(parent.id, tenant_id=tenant, require_current=True)
        assert overview is not None
        assert overview.model_metadata["input_claim_ids"] == sorted(str(c.id) for c in claims)
        assert overview.model_metadata["input_partitions"] > 1
        assert len(calls) > 1
        assert len(repo.get_children(parent.id, tenant_id=tenant, limit=2, offset=2)) == 2
    finally:
        store.close()


def test_retry_failed_consolidation_preserves_old_dispatch_and_is_idempotent():
    store = PostgresTestStore()
    try:
        task = store.enqueue_task(
            node_id="node", task_type="CONSOLIDATE_OVERVIEW", tenant_id="tenant"
        )
        with store.transaction() as conn:
            conn.execute("UPDATE consolidation_tasks SET status='FAILED' WHERE task_id=?", (task,))
            conn.execute(
                "UPDATE workflow_dispatches SET status='DEAD' WHERE aggregate_id=?", (task,)
            )
        assert store.retry_consolidation_task(task, tenant_id="tenant")
        assert not store.retry_consolidation_task(task, tenant_id="tenant")
        rows = (
            store.get_conn()
            .execute(
                "SELECT generation,status FROM workflow_dispatches WHERE aggregate_id=? ORDER BY generation",
                (task,),
            )
            .fetchall()
        )
        assert [(r["generation"], r["status"]) for r in rows] == [(1, "DEAD"), (2, "PENDING")]
    finally:
        store.close()


def test_repair_reprocesses_failed_source_without_erasing_original_failure(tmp_path, monkeypatch):
    from benchmarks.longmemeval import repair
    from engram.config import EngramConfig

    store = PostgresTestStore()
    repo = MemoryRepository(store)
    repo.ensure_schema()
    try:
        event, _ = store.record_event(
            pair_id="root",
            session_id="session",
            source="longmemeval",
            event_type="INGEST",
            tenant_id="tenant",
            payload={
                "turn_pair": {"user": {"content": "A real fact"}, "assistant": {"content": ""}}
            },
        )
        store.set_event_status(
            event, "FAILED", tenant_id="tenant", error_message="UngroundedExtraction: source span"
        )
        store.mark_aggregate_dispatches_dead("INGEST", event, "source span")
        cfg = EngramConfig(event_ledger={"dsn": store.dsn})
        state = SimpleNamespace(cfg=cfg, control_plane=store, memory_repository=repo)
        monkeypatch.setattr(repair, "use_tenant", lambda *_: "tenant")
        assert repair.prepare_history(state, SimpleNamespace(id="history"), tmp_path) == [event]
        assert repair.prepare_history(state, SimpleNamespace(id="history"), tmp_path) == [event]
        assert store.get_event(event, tenant_id="tenant")["status"] == "FAILED"
        rows = (
            store.get_conn()
            .execute(
                "SELECT event_id,state FROM ingest_reprocessings WHERE tenant_id=?", ("tenant",)
            )
            .fetchall()
        )
        assert len(rows) == 2
        child = next(r for r in rows if r["event_id"] != event)
        assert child["state"] == "PENDING"
        assert store.get_event(child["event_id"], tenant_id="tenant")["status"] == "RECEIVED"
    finally:
        store.close()
