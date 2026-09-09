"""Side-effecting Temporal Activities for the existing idempotent handlers."""

from __future__ import annotations

from temporalio import activity
from temporalio.exceptions import ApplicationError

from engram.consolidation.reconciliation import (
    ReconciliationContext,
    run_stale_overview_scan,
)
from engram.consolidation.worker import (
    ConsolidationContext,
    UnknownConsolidationTaskTypeError,
    _dispatch,
)
from engram.decay import run_daily
from engram.deps import get_state, make_ingest_context
from engram.ingest.worker import process_event
from engram.models.core import CoreModelError
from engram.storage.postgres import PostgresStore
from engram.tenancy import Tenant, TenantQuotas, set_current_tenant


@activity.defn(name="engram.process_ingest")
def process_ingest_activity(event_id: str) -> str:
    """Run the idempotent ingest implementation from the durable ledger."""
    try:
        state = get_state()
        result = process_event(make_ingest_context(state), event_id)
        if isinstance(state.control_plane, PostgresStore):
            state.control_plane.mark_aggregate_dispatches_complete("INGEST", event_id)
        return result
    except (ValueError, KeyError) as err:
        raise ApplicationError(str(err), type="InvalidIngest", non_retryable=True) from err
    except CoreModelError:
        # Provider outages are transient and governed by the workflow policy.
        raise
    finally:
        set_current_tenant(None)


@activity.defn(name="engram.mark_event_failed")
def mark_event_failed_activity(event_id: str, error: str) -> None:
    set_current_tenant(None)
    try:
        state = get_state()
        state.control_plane.set_event_status(event_id, "FAILED", error_message=error)
        if isinstance(state.control_plane, PostgresStore):
            state.control_plane.mark_aggregate_dispatches_complete("INGEST", event_id)
    finally:
        set_current_tenant(None)


@activity.defn(name="engram.process_consolidation")
def process_consolidation_activity(task_id: str) -> str:
    set_current_tenant(None)
    state = get_state()
    with state.control_plane.transaction() as conn:
        row = conn.execute(
            "UPDATE consolidation_tasks SET status = 'PROCESSING', "
            "started_at = coalesce(started_at, CURRENT_TIMESTAMP), "
            "retry_count = CASE WHEN status = 'PROCESSING' "
            "THEN retry_count + 1 ELSE retry_count END, error_message = NULL "
            "WHERE task_id = ? AND status IN ('PENDING', 'PROCESSING') "
            "RETURNING *",
            (task_id,),
        ).fetchone()
    if row is None:
        existing = (
            state.control_plane.get_conn()
            .execute(
                "SELECT status FROM consolidation_tasks WHERE task_id = ?",
                (task_id,),
            )
            .fetchone()
        )
        if existing is None:
            raise ApplicationError(
                f"unknown consolidation task: {task_id}",
                type="UnknownConsolidationTask",
                non_retryable=True,
            )
        if existing["status"] == "COMPLETE":
            if isinstance(state.control_plane, PostgresStore):
                state.control_plane.mark_aggregate_dispatches_complete("CONSOLIDATION", task_id)
            return "ALREADY_PROCESSED"
        raise ApplicationError(
            f"consolidation task {task_id} is {existing['status']}",
            type="InvalidConsolidationTaskState",
            non_retryable=True,
        )
    task = dict(row)
    task_tenant = str(task.get("tenant_id") or "_default")
    set_current_tenant(
        Tenant(
            tenant_id=task_tenant,
            display_name=task_tenant,
            api_key_hashes=[],
            quotas=TenantQuotas(),
            status="ACTIVE",
        )
    )
    try:
        ctx = ConsolidationContext(
            cfg=state.cfg,
            control_plane=state.control_plane,
            fs=state.fs,
            neo4j=state.neo4j,
            core=state.core,
            embed=state.embed,
            overview_cache=state.overview_cache,
        )
        _dispatch(ctx, task)
        with state.control_plane.transaction() as conn:
            conn.execute(
                "UPDATE consolidation_tasks SET status = 'COMPLETE', "
                "completed_at = CURRENT_TIMESTAMP, error_message = NULL "
                "WHERE task_id = ?",
                (task_id,),
            )
        if isinstance(state.control_plane, PostgresStore):
            state.control_plane.mark_aggregate_dispatches_complete("CONSOLIDATION", task_id)
    except Exception as err:
        # Keep PROCESSING so a Temporal retry can reclaim the same durable
        # task after an exception or worker crash. The previous code treated
        # this state as already processed and silently skipped the retry.
        with state.control_plane.transaction() as conn:
            conn.execute(
                "UPDATE consolidation_tasks SET error_message = ? "
                "WHERE task_id = ? AND status = 'PROCESSING'",
                (str(err)[:1000], task_id),
            )
        if isinstance(err, UnknownConsolidationTaskTypeError):
            raise ApplicationError(
                str(err),
                type="UnknownConsolidationTaskType",
                non_retryable=True,
            ) from err
        raise
    finally:
        set_current_tenant(None)
    return "COMPLETE"


@activity.defn(name="engram.mark_task_failed")
def mark_task_failed_activity(task_id: str, error: str) -> None:
    set_current_tenant(None)
    try:
        state = get_state()
        with state.control_plane.transaction() as conn:
            conn.execute(
                "UPDATE consolidation_tasks SET status = 'FAILED', "
                "completed_at = CURRENT_TIMESTAMP, error_message = ? "
                "WHERE task_id = ?",
                (error, task_id),
            )
        if isinstance(state.control_plane, PostgresStore):
            state.control_plane.mark_aggregate_dispatches_complete("CONSOLIDATION", task_id)
    finally:
        set_current_tenant(None)


@activity.defn(name="engram.run_reconciliation")
def run_reconciliation_activity() -> dict[str, int]:
    """Repair missing Temporal dispatches without duplicating active work."""
    state = get_state()
    if not isinstance(state.control_plane, PostgresStore):
        raise RuntimeError("Temporal reconciliation requires PostgresStore")
    set_current_tenant(None)
    try:
        activity.heartbeat("starting reconciliation")
        result = state.control_plane.repair_dispatches()
        activity.heartbeat("reconciliation complete")
        return result
    finally:
        set_current_tenant(None)


@activity.defn(name="engram.scan_stale_overviews")
def scan_stale_overviews_activity() -> int:
    """Run the expensive graph-wide stale-overview maintenance scan."""
    state = get_state()
    set_current_tenant(None)
    try:
        activity.heartbeat("starting stale overview scan")
        result = run_stale_overview_scan(
            ReconciliationContext(
                cfg=state.cfg,
                control_plane=state.control_plane,
                neo4j=state.neo4j,
            ),
            strict=True,
        )
        activity.heartbeat("stale overview scan complete")
        return result
    finally:
        set_current_tenant(None)


@activity.defn(name="engram.run_decay")
def run_decay_activity() -> int:
    """Run one global decay pass under Temporal retry and observability."""
    state = get_state()
    set_current_tenant(None)
    try:
        activity.heartbeat("starting decay")
        updated = run_daily(
            state.neo4j,
            state.cfg.decay,
            progress_callback=lambda count: activity.heartbeat(f"updated {count} nodes"),
            strict=True,
        )
        activity.heartbeat(f"decay complete: {updated} nodes")
        return updated
    finally:
        set_current_tenant(None)
