"""Dedicated Temporal worker process; never run this inside the API process."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

from temporalio.client import Client
from temporalio.worker import Worker

from engram.config import get_config
from engram.temporal.activities import (
    mark_event_failed_activity,
    mark_task_failed_activity,
    process_consolidation_activity,
    process_ingest_activity,
    run_decay_activity,
    run_reconciliation_activity,
    scan_stale_overviews_activity,
)
from engram.temporal.workflows import (
    ConsolidationWorkflow,
    DecayWorkflow,
    IngestWorkflow,
    ReconciliationWorkflow,
    StaleOverviewWorkflow,
)


async def run() -> None:
    cfg = get_config()
    if not cfg.temporal.enabled:
        raise RuntimeError("temporal.enabled must be true to run a Temporal worker")
    client = await Client.connect(cfg.temporal.address, namespace=cfg.temporal.namespace)
    worker_concurrency = cfg.temporal.worker_concurrency
    maintenance_concurrency = cfg.temporal.maintenance_worker_concurrency
    with (
        ThreadPoolExecutor(max_workers=worker_concurrency) as ingest_executor,
        ThreadPoolExecutor(max_workers=worker_concurrency) as consolidation_executor,
        ThreadPoolExecutor(max_workers=maintenance_concurrency) as maintenance_executor,
    ):
        async with (
            Worker(
                client,
                task_queue=cfg.temporal.ingest_task_queue,
                workflows=[IngestWorkflow],
                activities=[process_ingest_activity, mark_event_failed_activity],
                activity_executor=ingest_executor,
                max_concurrent_activities=worker_concurrency,
            ),
            Worker(
                client,
                task_queue=cfg.temporal.consolidation_task_queue,
                workflows=[ConsolidationWorkflow],
                activities=[process_consolidation_activity, mark_task_failed_activity],
                activity_executor=consolidation_executor,
                max_concurrent_activities=worker_concurrency,
            ),
            Worker(
                client,
                task_queue=cfg.temporal.maintenance_task_queue,
                workflows=[
                    ReconciliationWorkflow,
                    StaleOverviewWorkflow,
                    DecayWorkflow,
                ],
                activities=[
                    run_reconciliation_activity,
                    scan_stale_overviews_activity,
                    run_decay_activity,
                ],
                activity_executor=maintenance_executor,
                max_concurrent_activities=maintenance_concurrency,
            ),
        ):
            await asyncio.Future()


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
