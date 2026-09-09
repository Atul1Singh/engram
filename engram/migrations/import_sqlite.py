"""Maintenance-window importer from the legacy SQLite control plane."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from engram.storage.postgres import PostgresStore

TABLES = (
    "events", "fs_outbox", "extractions", "linked_entities", "consolidation_tasks",
    "bulk_jobs", "bulk_code_items", "tenants", "api_keys", "audit_log", "meta",
)


def import_sqlite(source: str | Path, store: PostgresStore) -> dict[str, int]:
    """Copy committed SQLite rows without overwriting target records.

    The caller must stop legacy workers first.  This intentionally excludes
    Temporal dispatches: new dispatch rows are reconstructed from pending
    events/tasks after validation, avoiding a split-brain cutover.
    """
    source_conn = sqlite3.connect(str(source))
    source_conn.row_factory = sqlite3.Row
    counts: dict[str, int] = {}
    for table in TABLES:
        exists = source_conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        if not exists:
            continue
        rows = [dict(row) for row in source_conn.execute(f"SELECT * FROM {table}").fetchall()]
        if not rows:
            counts[table] = 0
            continue
        columns = list(rows[0])
        placeholders = ", ".join("?" for _ in columns)
        values = [tuple(row[c] for c in columns) for row in rows]
        with store.transaction() as conn:
            conn.executemany(
                f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders}) ON CONFLICT DO NOTHING",
                values,
            )
        counts[table] = len(rows)
    source_conn.close()
    counts.update({f"dispatch_{key}": value for key, value in store.rebuild_dispatches().items()})
    return counts
