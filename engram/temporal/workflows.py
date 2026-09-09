"""Deterministic Temporal workflows.

Only opaque control-plane identifiers are accepted as workflow input.  This
keeps conversation text and credentials out of Temporal event history.
"""

from __future__ import annotations

from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError

_RETRY = RetryPolicy(
    initial_interval=timedelta(seconds=2),
    backoff_coefficient=2.0,
    maximum_interval=timedelta(minutes=2),
    maximum_attempts=8,
)

_MAINTENANCE_RETRY = RetryPolicy(
    initial_interval=timedelta(seconds=5),
    backoff_coefficient=2.0,
    maximum_interval=timedelta(minutes=5),
    maximum_attempts=5,
)


@workflow.defn(name="engram.ingest")
class IngestWorkflow:
    @workflow.run
    async def run(self, event_id: str) -> str:
        try:
            return await workflow.execute_activity(
                "engram.process_ingest",
                event_id,
                start_to_close_timeout=timedelta(minutes=10),
                retry_policy=_RETRY,
            )
        except ActivityError as err:
            # A terminal status belongs in the authoritative control plane,
            # never just in Temporal visibility history.
            await workflow.execute_activity(
                "engram.mark_event_failed",
                args=[event_id, str(err.cause)[:500]],
                start_to_close_timeout=timedelta(seconds=30),
                retry_policy=RetryPolicy(maximum_attempts=3),
            )
            raise ApplicationError("ingest exhausted retries", type="IngestFailed") from err


@workflow.defn(name="engram.consolidation")
class ConsolidationWorkflow:
    @workflow.run
    async def run(self, task_id: str) -> str:
        try:
            return await workflow.execute_activity(
                "engram.process_consolidation",
                task_id,
                start_to_close_timeout=timedelta(minutes=15),
                retry_policy=_RETRY,
            )
        except ActivityError as err:
            await workflow.execute_activity(
                "engram.mark_task_failed",
                args=[task_id, str(err.cause)[:500]],
                start_to_close_timeout=timedelta(seconds=30),
                retry_policy=RetryPolicy(maximum_attempts=3),
            )
            raise ApplicationError(
                "consolidation exhausted retries", type="ConsolidationFailed"
            ) from err


@workflow.defn(name="engram.reconciliation")
class ReconciliationWorkflow:
    @workflow.run
    async def run(self) -> dict[str, int]:
        return await workflow.execute_activity(
            "engram.run_reconciliation",
            start_to_close_timeout=timedelta(minutes=10),
            heartbeat_timeout=timedelta(minutes=2),
            retry_policy=_MAINTENANCE_RETRY,
        )


@workflow.defn(name="engram.stale_overview_scan")
class StaleOverviewWorkflow:
    @workflow.run
    async def run(self) -> int:
        return await workflow.execute_activity(
            "engram.scan_stale_overviews",
            start_to_close_timeout=timedelta(minutes=30),
            heartbeat_timeout=timedelta(minutes=2),
            retry_policy=_MAINTENANCE_RETRY,
        )


@workflow.defn(name="engram.decay")
class DecayWorkflow:
    @workflow.run
    async def run(self) -> int:
        return await workflow.execute_activity(
            "engram.run_decay",
            start_to_close_timeout=timedelta(hours=6),
            heartbeat_timeout=timedelta(minutes=5),
            retry_policy=_MAINTENANCE_RETRY,
        )
