"""Real acceptance transactions and session persistence in a private PG schema."""

import json
import os
from types import SimpleNamespace

import pytest

from benchmarks.lifecycle.adapter import session_id
from benchmarks.longmemeval import adapter
from benchmarks.longmemeval.dataset import History
from engram.config import EngramConfig, SessionCacheConfig
from engram.session.manager import SessionManager, SessionState
from engram.storage.memory_repository import MemoryRepository
from engram.storage.redis_cache import SessionCache
from tests.postgres_support import PostgresTestStore

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.environ.get("ENGRAM_TEST_DATABASE_URL"),
        reason="Requires an isolated PostgreSQL test database",
    ),
]


def test_role_preserving_acceptance_dispatch_and_resume(tmp_path, monkeypatch):
    import engram.api.app as app

    store = PostgresTestStore()
    try:
        MemoryRepository(store).ensure_schema()
        cfg = EngramConfig(event_ledger={"dsn": store.dsn})
        state = SimpleNamespace(control_plane=store, cfg=cfg)
        cache = SessionCache(SessionCacheConfig(backend="memory"), default_ttl_seconds=60)
        manager = SessionManager(
            cache,
            session_config=cfg.session,
            control_plane=store,
            canonical_memory_enabled=True,
            session_ttl_minutes=60,
        )
        monkeypatch.setattr(app, "get_state", lambda: state)
        monkeypatch.setattr(adapter, "manager_for", lambda _: manager)
        monkeypatch.setattr(adapter, "use_tenant", lambda *_: "_default")
        history = History(
            {
                "question_id": "integration",
                "question_type": "single-session-assistant",
                "question": "What was recommended?",
                "answer": "scoring-only-reference",
                "question_date": "2023-06-01",
                "haystack_session_ids": ["source-session"],
                "haystack_dates": ["2023-05-01"],
                "answer_session_ids": ["source-session"],
                "haystack_sessions": [
                    [
                        {"role": "user", "content": "Recommend a drink"},
                        {"role": "assistant", "content": "Try jasmine tea", "has_answer": True},
                        {"role": "user", "content": "Thanks"},
                    ]
                ],
            }
        )
        progress = SimpleNamespace(update=lambda **_: None)
        adapter.ingest_session(state, history, 1, tmp_path, progress)
        adapter.ingest_session(state, history, 1, tmp_path, progress)
        sid = session_id(history.id, 1)
        events = store.list_session_events(sid)
        assert len(events) == 2
        payloads = [
            json.loads(event["payload"]) if isinstance(event["payload"], str) else event["payload"]
            for event in events
        ]
        assert "jasmine tea" in payloads[0]["turn_pair"]["assistant"]["content"]
        assert payloads[1]["turn_pair"]["assistant"]["content"] == ""
        assert "scoring-only-reference" not in json.dumps(payloads)
        assert "has_answer" not in json.dumps(payloads)
        persisted = SessionState.from_payload(store.get_session_state(sid, tenant_id="_default"))
        assert [turn.role for turn in persisted.turns] == ["user", "assistant", "user"]
        assert all(turn.canonical_ingested for turn in persisted.turns)
        dispatches = (
            store.get_conn()
            .execute(
                "SELECT aggregate_id FROM workflow_dispatches WHERE workflow_type = ?", ("INGEST",)
            )
            .fetchall()
        )
        assert {row["aggregate_id"] for row in dispatches} == {
            event["event_id"] for event in events
        }
    finally:
        store.close()
