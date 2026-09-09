"""Read-only validation helpers for a SQLite to Postgres control-plane cutover."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from engram.migrations.import_sqlite import TABLES
from engram.storage.postgres import PostgresStore


def source_table_counts(source: str | Path) -> dict[str, int]:
    """Count supported control-plane tables in a stopped SQLite ledger."""
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"SQLite source database not found: {path}")
    conn = sqlite3.connect(path)
    try:
        tables = {
            str(row[0])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        return {
            table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            if table in tables else 0
            for table in TABLES
        }
    finally:
        conn.close()


def target_table_counts(store: PostgresStore) -> dict[str, int]:
    """Count target tables after the Postgres schema has been migrated."""
    conn = store.get_conn()
    try:
        return {
            table: int(conn.execute(f"SELECT COUNT(*) AS count FROM {table}").fetchone()["count"])
            for table in TABLES
        }
    except Exception as err:
        raise RuntimeError(
            "Postgres control-plane schema is unavailable; run 'engram postgres-migrate' first"
        ) from err


def preflight_sqlite_import(source: str | Path, store: PostgresStore) -> dict[str, Any]:
    """Report source/target state before import; performs no writes."""
    source_counts = source_table_counts(source)
    target_counts = target_table_counts(store)
    return {
        "source": str(Path(source)),
        "source_counts": source_counts,
        "target_counts": target_counts,
        "target_empty": not any(target_counts.values()),
    }


def validate_sqlite_import(source: str | Path, store: PostgresStore) -> dict[str, Any]:
    """Compare source and target counts after importing into an empty target."""
    source_counts = source_table_counts(source)
    target_counts = target_table_counts(store)
    mismatches = {
        table: {"source": source_counts[table], "target": target_counts[table]}
        for table in TABLES
        if source_counts[table] != target_counts[table]
    }
    dispatches = store.get_conn().execute(
        "SELECT COUNT(*) AS count FROM workflow_dispatches"
    ).fetchone()
    return {
        "source_counts": source_counts,
        "target_counts": target_counts,
        "workflow_dispatch_count": int(dispatches["count"]),
        "valid": not mismatches,
        "mismatches": mismatches,
    }
