"""Transactional-outbox dispatcher for starting Temporal workflows."""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from typing import Any

from temporalio.client import (
    Client,
    Schedule,
    ScheduleActionStartWorkflow,
    ScheduleAlreadyRunningError,
    ScheduleIntervalSpec,
    ScheduleOverlapPolicy,
    SchedulePolicy,
    ScheduleSpec,
    ScheduleUpdate,
    ScheduleUpdateInput,
)
from temporalio.common import WorkflowIDConflictPolicy, WorkflowIDReusePolicy

from engram.config import EngramConfig, get_config
from engram.storage.postgres import PostgresStore
from engram.temporal.workflows import (
    ConsolidationWorkflow,
    DecayWorkflow,
    IngestWorkflow,
    ReconciliationWorkflow,
    StaleOverviewWorkflow,
)

log = logging.getLogger(__name__)


def build_maintenance_schedules(cfg: EngramConfig) -> dict[str, Schedule]:
    """Build the desired server-side schedules from application config."""
    queue = cfg.temporal.maintenance_task_queue
    no_overlap = SchedulePolicy(
        overlap=ScheduleOverlapPolicy.SKIP,
        catchup_window=timedelta(minutes=10),
    )
    schedules: dict[str, Schedule] = {}
    if cfg.event_ledger.reconciliation_interval_seconds > 0:
        schedules["engram-reconciliation"] = Schedule(
            action=ScheduleActionStartWorkflow(
                ReconciliationWorkflow.run,
                id="engram:maintenance:reconciliation",
                task_queue=queue,
                execution_timeout=timedelta(minutes=15),
            ),
            spec=ScheduleSpec(
                intervals=[
                    ScheduleIntervalSpec(
                        every=timedelta(
                            seconds=cfg.event_ledger.reconciliation_interval_seconds
                        )
                    )
                ]
            ),
            policy=no_overlap,
        )
    schedules["engram-stale-overview-scan"] = Schedule(
        action=ScheduleActionStartWorkflow(
            StaleOverviewWorkflow.run,
            id="engram:maintenance:stale-overview-scan",
            task_queue=queue,
            execution_timeout=timedelta(minutes=45),
        ),
        spec=ScheduleSpec(
            intervals=[
                ScheduleIntervalSpec(
                    every=timedelta(
                        seconds=cfg.event_ledger.stale_overview_scan_interval_seconds
                    )
                )
            ]
        ),
        policy=no_overlap,
    )
    schedules["engram-decay"] = Schedule(
        action=ScheduleActionStartWorkflow(
            DecayWorkflow.run,
            id="engram:maintenance:decay",
            task_queue=queue,
            execution_timeout=timedelta(hours=7),
        ),
        spec=ScheduleSpec(
            cron_expressions=[cfg.decay.schedule],
            time_zone_name=cfg.decay.schedule_timezone,
        ),
        policy=SchedulePolicy(
            overlap=ScheduleOverlapPolicy.SKIP,
            catchup_window=timedelta(hours=24),
        ),
    )
    return schedules


async def ensure_maintenance_schedules(client: Client, cfg: EngramConfig) -> None:
    """Create schedules once and update their definitions after config changes."""
    for schedule_id, schedule in build_maintenance_schedules(cfg).items():
        try:
            await client.create_schedule(schedule_id, schedule)
            log.info("created Temporal schedule", extra={"schedule_id": schedule_id})
        except ScheduleAlreadyRunningError:
            handle = client.get_schedule_handle(schedule_id)

            def apply_schedule(
                _input: ScheduleUpdateInput,
                desired: Schedule = schedule,
            ) -> ScheduleUpdate:
                return ScheduleUpdate(schedule=desired)

            await handle.update(apply_schedule)
            log.info("updated Temporal schedule", extra={"schedule_id": schedule_id})


_WORKFLOWS: dict[str, Any] = {
    "INGEST": IngestWorkflow,
    "CONSOLIDATION": ConsolidationWorkflow,
}


async def run() -> None:
    cfg = get_config()
    if not cfg.temporal.enabled or cfg.event_ledger.backend != "postgres":
        raise RuntimeError("Temporal dispatcher requires temporal.enabled and Postgres control plane")
    if not cfg.event_ledger.dsn:
        raise RuntimeError("Temporal dispatcher requires event_ledger.dsn")
    store = PostgresStore(
        cfg.event_ledger.dsn,
        initialize_schema=False,
        ingest_task_queue=cfg.temporal.ingest_task_queue,
        consolidation_task_queue=cfg.temporal.consolidation_task_queue,
    )
    try:
        client = await Client.connect(
            cfg.temporal.address,
            namespace=cfg.temporal.namespace,
        )
        await ensure_maintenance_schedules(client, cfg)
        while True:
            try:
                dispatches = store.claim_dispatches()
            except Exception:
                log.exception("failed to claim Temporal dispatches")
                await asyncio.sleep(cfg.temporal.dispatch_interval_seconds)
                continue
            for dispatch in dispatches:
                workflow = _WORKFLOWS.get(str(dispatch["workflow_type"]))
                if workflow is None:
                    error = f"unsupported workflow type: {dispatch['workflow_type']}"
                    log.error(error, extra={"dispatch_id": dispatch["dispatch_id"]})
                    store.mark_dispatch_failed(dispatch["dispatch_id"], error)
                    continue
                try:
                    handle: Any = await client.start_workflow(
                        workflow,
                        dispatch["aggregate_id"],
                        id=dispatch["workflow_id"],
                        task_queue=dispatch["task_queue"],
                        id_conflict_policy=WorkflowIDConflictPolicy.USE_EXISTING,
                        id_reuse_policy=WorkflowIDReusePolicy.ALLOW_DUPLICATE_FAILED_ONLY,
                    )
                    store.mark_dispatch_started(
                        dispatch["dispatch_id"], handle.first_execution_run_id
                    )
                except Exception as err:
                    log.exception(
                        "temporal dispatch failed",
                        extra={"dispatch_id": dispatch["dispatch_id"]},
                    )
                    store.release_dispatch(dispatch["dispatch_id"], str(err))
            await asyncio.sleep(cfg.temporal.dispatch_interval_seconds)
    finally:
        store.close()


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
