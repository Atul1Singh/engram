"""PostgreSQL implementation of Engram's durable control plane.

The public methods deliberately mirror :class:`SqliteStore` so callers can
move to Postgres without changing ingest semantics.  The compatibility cursor
also lets the few legacy read-only SQL call sites keep their SQLite ``?``
placeholders while the migration to repository methods happens incrementally.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from engram.storage.sqlite import SqliteStore
from engram.tenancy import DEFAULT_TENANT_ID

try:  # Do not make the SQLite-only test suite require a Postgres driver.
    import psycopg
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool
except ImportError:  # pragma: no cover - exercised only without production deps
    psycopg = None  # type: ignore[assignment]
    ConnectionPool = None  # type: ignore[assignment,misc]
    dict_row = None  # type: ignore[assignment]


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY, pair_id TEXT NOT NULL, tenant_id TEXT NOT NULL DEFAULT '_default',
    session_id TEXT, source TEXT NOT NULL, event_type TEXT NOT NULL, payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'RECEIVED', retry_count INTEGER NOT NULL DEFAULT 0,
    error_message TEXT, created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    processed_at TIMESTAMPTZ
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_events_tenant_pair ON events(tenant_id, pair_id);
CREATE INDEX IF NOT EXISTS idx_events_status ON events(status, created_at);
CREATE INDEX IF NOT EXISTS idx_events_tenant ON events(tenant_id, status, created_at);
CREATE TABLE IF NOT EXISTS fs_outbox (
    event_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL DEFAULT '_default', source_uri TEXT NOT NULL,
    state TEXT NOT NULL, retry_count INTEGER NOT NULL DEFAULT 0,
    written_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP, last_attempt TIMESTAMPTZ,
    error_message TEXT
);
CREATE TABLE IF NOT EXISTS extractions (
    event_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL DEFAULT '_default', resolved_text TEXT NOT NULL,
    triplets TEXT NOT NULL, l0_abstract TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS linked_entities (
    event_id TEXT NOT NULL, tenant_id TEXT NOT NULL DEFAULT '_default', triplet_idx INTEGER NOT NULL,
    subject_node_id TEXT, object_node_id TEXT, PRIMARY KEY(event_id, triplet_idx)
);
CREATE TABLE IF NOT EXISTS consolidation_tasks (
    task_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL DEFAULT '_default', node_id TEXT NOT NULL,
    task_type TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', priority INTEGER NOT NULL DEFAULT 5,
    scheduled_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP, started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ, retry_count INTEGER NOT NULL DEFAULT 0, error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_tasks_pending_unique
    ON consolidation_tasks(tenant_id, node_id, task_type) WHERE status IN ('PENDING', 'PROCESSING');
CREATE INDEX IF NOT EXISTS idx_tasks_status ON consolidation_tasks(status, priority, scheduled_at);
CREATE TABLE IF NOT EXISTS bulk_jobs (
    job_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL DEFAULT '_default', source TEXT NOT NULL,
    filename TEXT, dry_run BOOLEAN NOT NULL DEFAULT FALSE, status TEXT NOT NULL,
    total_count INTEGER NOT NULL DEFAULT 0, accepted_count INTEGER NOT NULL DEFAULT 0,
    rejected_count INTEGER NOT NULL DEFAULT 0, rejected_rows TEXT NOT NULL DEFAULT '[]',
    event_ids TEXT NOT NULL DEFAULT '[]', created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS bulk_code_items (
    job_id TEXT NOT NULL, tenant_id TEXT NOT NULL DEFAULT '_default', row_number INTEGER NOT NULL,
    path TEXT NOT NULL, status TEXT NOT NULL, node_count INTEGER NOT NULL DEFAULT 0,
    relationship_count INTEGER NOT NULL DEFAULT 0, error_message TEXT, project_uri TEXT,
    PRIMARY KEY(job_id, row_number)
);
CREATE TABLE IF NOT EXISTS tenants (
    tenant_id TEXT PRIMARY KEY, payload TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS api_keys (
    key_hash TEXT PRIMARY KEY, tenant_id TEXT NOT NULL REFERENCES tenants(tenant_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP, last_used_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_api_keys_tenant ON api_keys(tenant_id);
CREATE TABLE IF NOT EXISTS audit_log (
    audit_id TEXT PRIMARY KEY, ts TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    tenant_id TEXT NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL, target TEXT,
    request_id TEXT, details TEXT, remote_addr TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_tenant_ts ON audit_log(tenant_id, ts);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY, value TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS workflow_dispatches (
    dispatch_id TEXT PRIMARY KEY, workflow_type TEXT NOT NULL, aggregate_id TEXT NOT NULL,
    generation INTEGER NOT NULL DEFAULT 1, tenant_id TEXT NOT NULL DEFAULT '_default',
    task_queue TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', workflow_id TEXT NOT NULL,
    workflow_run_id TEXT, attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    dispatched_at TIMESTAMPTZ, updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(workflow_type, aggregate_id, generation)
);
CREATE INDEX IF NOT EXISTS idx_workflow_dispatches_pending
    ON workflow_dispatches(status, created_at) WHERE status = 'PENDING';
"""


def _sql(sql: str) -> str:
    """Translate the small SQLite dialect subset used by legacy callers."""
    sql = sql.replace("datetime('now')", "CURRENT_TIMESTAMP")
    sql = sql.replace("INSERT OR IGNORE", "INSERT")
    sql = re.sub(r"\?", "%s", sql)
    return sql


class _Cursor:
    def __init__(self, cursor: Any) -> None:
        self._cursor = cursor

    @property
    def rowcount(self) -> int:
        return self._cursor.rowcount

    def fetchone(self):
        return self._cursor.fetchone()

    def fetchall(self):
        return self._cursor.fetchall()


class _Connection:
    def __init__(self, conn: Any) -> None:
        self.raw = conn

    def execute(self, sql: str, params: Any = None) -> _Cursor:
        cur = self.raw.cursor()
        cur.execute(_sql(sql), params or ())
        return _Cursor(cur)

    def executemany(self, sql: str, params: Any) -> _Cursor:
        cur = self.raw.cursor()
        cur.executemany(_sql(sql), params)
        return _Cursor(cur)


class PostgresStore(SqliteStore):
    """Production control plane backed by PostgreSQL.

    ``SqliteStore`` supplies compatible query helpers; methods with SQLite
    conflict syntax or locking semantics are overridden below.
    """

    def __init__(
        self,
        dsn: str,
        *,
        initialize_schema: bool = True,
        ingest_task_queue: str = "engram-ingest",
        consolidation_task_queue: str = "engram-consolidation",
    ) -> None:
        if ConnectionPool is None:
            raise RuntimeError("Postgres control plane requires psycopg[binary,pool]")
        self.dsn = dsn
        self.ingest_task_queue = ingest_task_queue
        self.consolidation_task_queue = consolidation_task_queue
        self._tls = threading.local()
        self._pool = ConnectionPool(
            conninfo=dsn,
            min_size=1,
            max_size=12,
            kwargs={"autocommit": True, "row_factory": dict_row},
            open=True,
        )
        if initialize_schema:
            with self._pool.connection() as raw, raw.cursor() as cur:
                cur.execute(SCHEMA_SQL)

    def close(self) -> None:
        raw = getattr(self._tls, "conn", None)
        if raw is not None and not raw.closed:
            raw.close()
        self._tls.conn = None
        self._pool.close()

    def get_conn(self) -> _Connection:  # type: ignore[override]
        raw = getattr(self._tls, "conn", None)
        if raw is None or raw.closed:
            raw = psycopg.connect(self.dsn, autocommit=True, row_factory=dict_row)
            self._tls.conn = raw
        return _Connection(raw)

    @contextmanager
    def transaction(self) -> Iterator[_Connection]:  # type: ignore[override]
        raw = getattr(self._tls, "conn", None)
        if raw is None or raw.closed:
            raw = psycopg.connect(self.dsn, autocommit=True, row_factory=dict_row)
            self._tls.conn = raw
        with raw.transaction():
            yield _Connection(raw)

    def record_event(
        self,
        *,
        pair_id: str,
        session_id: str | None,
        source: str,
        event_type: str,
        payload: dict[str, Any],
        tenant_id: str = DEFAULT_TENANT_ID,
    ) -> tuple[str, bool]:
        event_id = f"evt-{uuid.uuid4().hex[:12]}"
        with self.transaction() as conn:
            row = conn.execute(
                "INSERT INTO events (event_id, pair_id, tenant_id, session_id, source, "
                "event_type, payload) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (tenant_id, pair_id) DO NOTHING RETURNING event_id",
                (event_id, pair_id, tenant_id, session_id, source, event_type, json.dumps(payload)),
            ).fetchone()
            if row:
                self._enqueue_dispatch_in_tx(
                    conn, "INGEST", event_id, tenant_id, generation=1
                )
                return event_id, True
            existing = conn.execute(
                "SELECT event_id FROM events WHERE tenant_id = ? AND pair_id = ?",
                (tenant_id, pair_id),
            ).fetchone()
            return str(existing["event_id"]), False

    def retry_event(self, event_id: str, *, tenant_id: str) -> dict[str, Any] | None:
        """Create a new workflow generation for a failed event atomically."""
        with self.transaction() as conn:
            row = conn.execute(
                "UPDATE events SET status = 'RECEIVED', error_message = NULL, "
                "retry_count = retry_count + 1, processed_at = NULL "
                "WHERE event_id = ? AND tenant_id = ? AND status = 'FAILED' "
                "RETURNING retry_count", (event_id, tenant_id),
            ).fetchone()
            if row is None:
                return None
            generation = self._next_dispatch_generation_in_tx(conn, "INGEST", event_id)
            self._enqueue_dispatch_in_tx(
                conn, "INGEST", event_id, tenant_id, generation=generation
            )
        return self.get_event(event_id, tenant_id=tenant_id)

    def requeue_event(
        self,
        event_id: str,
        *,
        increment_retry: bool = True,
    ) -> bool:
        """Requeue an event and its Temporal workflow atomically."""
        retry_sql = "retry_count = retry_count + 1, " if increment_retry else ""
        with self.transaction() as conn:
            row = conn.execute(
                f"UPDATE events SET status = 'RECEIVED', {retry_sql}"
                "error_message = NULL, processed_at = NULL WHERE event_id = ? "
                "RETURNING tenant_id",
                (event_id,),
            ).fetchone()
            if row is None:
                return False
            generation = self._next_dispatch_generation_in_tx(conn, "INGEST", event_id)
            self._enqueue_dispatch_in_tx(
                conn,
                "INGEST",
                event_id,
                str(row["tenant_id"]),
                generation=generation,
            )
        return True

    @staticmethod
    def _next_dispatch_generation_in_tx(
        conn: _Connection,
        workflow_type: str,
        aggregate_id: str,
    ) -> int:
        row = conn.execute(
            "SELECT COALESCE(MAX(generation), 0) + 1 AS generation "
            "FROM workflow_dispatches WHERE workflow_type = ? AND aggregate_id = ?",
            (workflow_type, aggregate_id),
        ).fetchone()
        return int(row["generation"])

    def _enqueue_dispatch_in_tx(
        self,
        conn: _Connection,
        workflow_type: str,
        aggregate_id: str,
        tenant_id: str,
        *,
        generation: int = 1,
        task_queue: str | None = None,
    ) -> str:
        dispatch_id = f"dsp-{uuid.uuid4().hex[:16]}"
        prefix = "ingest" if workflow_type == "INGEST" else "consolidation"
        default_queue = (
            self.ingest_task_queue
            if workflow_type == "INGEST"
            else self.consolidation_task_queue
        )
        queue = task_queue or default_queue
        workflow_id = f"{prefix}:{aggregate_id}:{generation}"
        row = conn.execute(
            "INSERT INTO workflow_dispatches (dispatch_id, workflow_type, aggregate_id, generation, "
            "tenant_id, task_queue, workflow_id) VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (workflow_type, aggregate_id, generation) DO NOTHING RETURNING dispatch_id",
            (dispatch_id, workflow_type, aggregate_id, generation, tenant_id, queue, workflow_id),
        ).fetchone()
        return str(row["dispatch_id"]) if row else ""

    def enqueue_task(
        self,
        *,
        node_id: str,
        task_type: str,
        priority: int = 5,
        tenant_id: str = DEFAULT_TENANT_ID,
    ) -> str | None:
        task_id = f"task-{uuid.uuid4().hex[:12]}"
        with self.transaction() as conn:
            row = conn.execute(
                "INSERT INTO consolidation_tasks "
                "(task_id, tenant_id, node_id, task_type, priority, scheduled_at) "
                "VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP) "
                "ON CONFLICT DO NOTHING RETURNING task_id",
                (task_id, tenant_id, node_id, task_type, priority),
            ).fetchone()
            if not row:
                return None
            self._enqueue_dispatch_in_tx(conn, "CONSOLIDATION", task_id, tenant_id)
            return task_id

    def claim_dispatches(self, *, limit: int = 32) -> list[dict[str, Any]]:
        """Claim work with SKIP LOCKED so dispatcher replicas cannot double-start it."""
        with self.transaction() as conn:
            # A dispatcher can die after claiming a row but before it contacts
            # Temporal.  Returning only old claims prevents a permanently
            # wedged outbox while leaving in-flight network calls untouched.
            conn.execute(
                "UPDATE workflow_dispatches SET status = 'PENDING', updated_at = CURRENT_TIMESTAMP "
                "WHERE status = 'DISPATCHING' "
                "AND updated_at < CURRENT_TIMESTAMP - INTERVAL '5 minutes'"
            )
            rows = conn.execute(
                "WITH picked AS (SELECT dispatch_id FROM workflow_dispatches "
                "WHERE status = 'PENDING' ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT ?) "
                "UPDATE workflow_dispatches d SET status = 'DISPATCHING', attempts = attempts + 1, "
                "updated_at = CURRENT_TIMESTAMP FROM picked WHERE d.dispatch_id = picked.dispatch_id "
                "RETURNING d.*", (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def mark_dispatch_started(self, dispatch_id: str, run_id: str | None = None) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE workflow_dispatches SET status = 'STARTED', workflow_run_id = ?, "
                "dispatched_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP "
                "WHERE dispatch_id = ? AND status = 'DISPATCHING'",
                (run_id, dispatch_id),
            )

    def mark_aggregate_dispatches_complete(
        self,
        workflow_type: str,
        aggregate_id: str,
    ) -> None:
        """Close active outbox rows after their durable aggregate finishes."""
        with self.transaction() as conn:
            conn.execute(
                "UPDATE workflow_dispatches SET status = 'COMPLETE', "
                "updated_at = CURRENT_TIMESTAMP WHERE workflow_type = ? "
                "AND aggregate_id = ? "
                "AND status IN ('PENDING', 'DISPATCHING', 'STARTED')",
                (workflow_type, aggregate_id),
            )

    def release_dispatch(self, dispatch_id: str, error: str) -> None:
        """Release only a claim still owned by the dispatcher.

        A workflow can finish between ``start_workflow`` reaching Temporal
        and the client receiving its response.  In that race the activity
        marks the row COMPLETE first; an unconditional update here would
        incorrectly reopen completed work.
        """
        with self.transaction() as conn:
            conn.execute(
                "UPDATE workflow_dispatches SET status = 'PENDING', last_error = ?, "
                "updated_at = CURRENT_TIMESTAMP WHERE dispatch_id = ? "
                "AND status = 'DISPATCHING'",
                (error[:1000], dispatch_id),
            )

    def mark_dispatch_failed(self, dispatch_id: str, error: str) -> None:
        """Quarantine a poison outbox row instead of retrying it forever."""
        with self.transaction() as conn:
            conn.execute(
                "UPDATE workflow_dispatches SET status = 'FAILED', "
                "last_error = ?, updated_at = CURRENT_TIMESTAMP "
                "WHERE dispatch_id = ?",
                (error[:1000], dispatch_id),
            )

    def repair_dispatches(self, *, limit: int = 200) -> dict[str, int]:
        """Create missing workflow outbox rows without duplicating active work.

        Temporal owns retries for workflows that already have an active
        dispatch. This repair pass only addresses control-plane rows for which
        no PENDING, DISPATCHING, or STARTED dispatch exists.
        """
        counts = {"ingest": 0, "consolidation": 0}
        with self.transaction() as conn:
            events = conn.execute(
                "SELECT e.event_id, e.tenant_id FROM events e "
                "WHERE e.status IN ('RECEIVED', 'PROCESSING', 'GATED_STORE', 'INDEXED') "
                "AND NOT EXISTS (SELECT 1 FROM workflow_dispatches d "
                "WHERE d.workflow_type = 'INGEST' AND d.aggregate_id = e.event_id "
                "AND d.status IN ('PENDING', 'DISPATCHING', 'STARTED')) "
                "ORDER BY e.created_at LIMIT ? FOR UPDATE SKIP LOCKED",
                (limit,),
            ).fetchall()
            for event in events:
                event_id = str(event["event_id"])
                generation = self._next_dispatch_generation_in_tx(
                    conn, "INGEST", event_id
                )
                if self._enqueue_dispatch_in_tx(
                    conn,
                    "INGEST",
                    event_id,
                    str(event["tenant_id"]),
                    generation=generation,
                ):
                    counts["ingest"] += 1

            tasks = conn.execute(
                "SELECT t.task_id, t.tenant_id FROM consolidation_tasks t "
                "WHERE t.status IN ('PENDING', 'PROCESSING') "
                "AND NOT EXISTS (SELECT 1 FROM workflow_dispatches d "
                "WHERE d.workflow_type = 'CONSOLIDATION' "
                "AND d.aggregate_id = t.task_id "
                "AND d.status IN ('PENDING', 'DISPATCHING', 'STARTED')) "
                "ORDER BY t.created_at LIMIT ? FOR UPDATE SKIP LOCKED",
                (limit,),
            ).fetchall()
            for task in tasks:
                task_id = str(task["task_id"])
                generation = self._next_dispatch_generation_in_tx(
                    conn, "CONSOLIDATION", task_id
                )
                if self._enqueue_dispatch_in_tx(
                    conn,
                    "CONSOLIDATION",
                    task_id,
                    str(task["tenant_id"]),
                    generation=generation,
                ):
                    counts["consolidation"] += 1
        return counts

    def rebuild_dispatches(self) -> dict[str, int]:
        """Recreate dispatch rows after a stopped legacy-worker cutover."""
        counts = {"ingest": 0, "consolidation": 0}
        with self.transaction() as conn:
            conn.execute("UPDATE events SET status = 'RECEIVED' WHERE status = 'PROCESSING'")
            conn.execute(
                "UPDATE consolidation_tasks SET status = 'PENDING', started_at = NULL "
                "WHERE status = 'PROCESSING'"
            )
            events = conn.execute(
                "SELECT event_id, tenant_id FROM events "
                "WHERE status IN ('RECEIVED', 'GATED_STORE', 'INDEXED')"
            ).fetchall()
            for event in events:
                if self._enqueue_dispatch_in_tx(
                    conn,
                    "INGEST",
                    str(event["event_id"]),
                    str(event["tenant_id"]),
                    generation=self._next_dispatch_generation_in_tx(
                        conn, "INGEST", str(event["event_id"])
                    ),
                ):
                    counts["ingest"] += 1
            tasks = conn.execute(
                "SELECT task_id, tenant_id FROM consolidation_tasks WHERE status = 'PENDING'"
            ).fetchall()
            for task in tasks:
                if self._enqueue_dispatch_in_tx(
                    conn,
                    "CONSOLIDATION",
                    str(task["task_id"]),
                    str(task["tenant_id"]),
                    generation=self._next_dispatch_generation_in_tx(
                        conn, "CONSOLIDATION", str(task["task_id"])
                    ),
                ):
                    counts["consolidation"] += 1
        return counts

    def save_extraction(self, event_id: str, resolved_text: str, triplets: list[dict[str, Any]],
                        l0_abstract: str, *, tenant_id: str = DEFAULT_TENANT_ID) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO extractions (event_id, tenant_id, resolved_text, triplets, l0_abstract) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT (event_id) DO UPDATE SET "
                "tenant_id=EXCLUDED.tenant_id, resolved_text=EXCLUDED.resolved_text, "
                "triplets=EXCLUDED.triplets, l0_abstract=EXCLUDED.l0_abstract",
                (event_id, tenant_id, resolved_text, json.dumps(triplets), l0_abstract),
            )

    def fs_outbox_write(self, event_id: str, source_uri: str, *,
                        tenant_id: str = DEFAULT_TENANT_ID) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO fs_outbox (event_id, tenant_id, source_uri, state, written_at) "
                "VALUES (?, ?, ?, 'WRITTEN', CURRENT_TIMESTAMP) ON CONFLICT (event_id) DO UPDATE SET "
                "tenant_id=EXCLUDED.tenant_id, source_uri=EXCLUDED.source_uri, state='WRITTEN', "
                "written_at=CURRENT_TIMESTAMP",
                (event_id, tenant_id, source_uri),
            )

    def save_linked_entities(
        self,
        rows: list[tuple[str, str, int, str | None, str | None]],
    ) -> None:
        """Persist resolved endpoints using PostgreSQL UPSERT syntax."""
        if not rows:
            return
        with self.transaction() as conn:
            conn.executemany(
                "INSERT INTO linked_entities "
                "(event_id, tenant_id, triplet_idx, subject_node_id, object_node_id) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT (event_id, triplet_idx) DO UPDATE SET "
                "tenant_id = EXCLUDED.tenant_id, "
                "subject_node_id = EXCLUDED.subject_node_id, "
                "object_node_id = EXCLUDED.object_node_id",
                rows,
            )

    def save_bulk_job(self, **kwargs: Any) -> None:
        # Preserve the existing API's replace semantics with a portable UPSERT.
        status = kwargs["status"]
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO bulk_jobs (job_id, tenant_id, source, filename, dry_run, status, total_count, "
                "accepted_count, rejected_count, rejected_rows, event_ids, completed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CASE WHEN ? THEN CURRENT_TIMESTAMP ELSE NULL END) "
                "ON CONFLICT (job_id) DO UPDATE SET tenant_id=EXCLUDED.tenant_id, source=EXCLUDED.source, "
                "filename=EXCLUDED.filename, dry_run=EXCLUDED.dry_run, status=EXCLUDED.status, "
                "total_count=EXCLUDED.total_count, accepted_count=EXCLUDED.accepted_count, "
                "rejected_count=EXCLUDED.rejected_count, rejected_rows=EXCLUDED.rejected_rows, "
                "event_ids=EXCLUDED.event_ids, completed_at=EXCLUDED.completed_at",
                (kwargs["job_id"], kwargs["tenant_id"], kwargs["source"], kwargs["filename"],
                 kwargs["dry_run"], status, kwargs["total_count"], kwargs["accepted_count"],
                 kwargs["rejected_count"], json.dumps(kwargs["rejected_rows"]),
                 json.dumps(kwargs["event_ids"]), status != "QUEUED"),
            )
