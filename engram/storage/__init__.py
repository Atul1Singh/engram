"""Storage backends."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, TypeAlias

if TYPE_CHECKING:
    from engram.config import EngramConfig
    from engram.storage.postgres import PostgresStore
    from engram.storage.sqlite import SqliteStore

    ControlPlaneStoreType: TypeAlias = SqliteStore | PostgresStore
else:
    ControlPlaneStoreType = Any


class ControlPlaneStore(Protocol):
    """Durable event/control-plane operations shared by SQLite and Postgres."""

    def get_conn(self): ...
    def transaction(self): ...
    def record_event(self, **kwargs): ...
    def get_event(self, event_id: str, **kwargs): ...
    def set_event_status(self, event_id: str, status: str, *args, **kwargs): ...
    def requeue_event(self, event_id: str, **kwargs): ...
    def save_linked_entities(self, rows): ...
    def enqueue_task(self, **kwargs): ...
    def queue_depth(self, **kwargs): ...


def build_control_plane_store(cfg: EngramConfig) -> ControlPlaneStoreType:
    """Build the configured control plane without initializing unrelated services."""
    if cfg.event_ledger.backend == "postgres":
        from engram.storage.postgres import PostgresStore

        return PostgresStore(
            cfg.event_ledger.dsn or "",
            initialize_schema=False,
            ingest_task_queue=cfg.temporal.ingest_task_queue,
            consolidation_task_queue=cfg.temporal.consolidation_task_queue,
        )

    from engram.storage.sqlite import SqliteStore

    return SqliteStore(cfg.event_ledger.path)
