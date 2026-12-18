"""Read-only Temporal history accounting for native ingestion activities."""
from __future__ import annotations

import asyncio
from collections import defaultdict
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from .ledger import append, read


def milliseconds(timestamp):
    return timestamp.seconds*1000+timestamp.nanos/1_000_000


def activity_rows(history, workflow_id, run_id=None):
    scheduled,started,terminal={},{},{}
    outcomes={"completed":"COMPLETED","failed":"FAILED","timed_out":"TIMED_OUT","canceled":"CANCELED"}
    for event in history.events:
        if event.HasField("activity_task_scheduled_event_attributes"):
            attributes=event.activity_task_scheduled_event_attributes
            scheduled[event.event_id]={"activity_id":attributes.activity_id,"activity_type":attributes.activity_type.name,"scheduled_ms":milliseconds(event.event_time)}
        elif event.HasField("activity_task_started_event_attributes"):
            attributes=event.activity_task_started_event_attributes
            started[attributes.scheduled_event_id]={"started_ms":milliseconds(event.event_time),"attempt":attributes.attempt}
        else:
            for field,status in outcomes.items():
                name=f"activity_task_{field}_event_attributes"
                if event.HasField(name):
                    attributes=getattr(event,name)
                    terminal[attributes.scheduled_event_id]={"finished_ms":milliseconds(event.event_time),"status":status}
                    break
    rows=[]
    for identity,schedule in scheduled.items():
        start=started.get(identity,{})
        end=terminal.get(identity,{})
        attempt=start.get("attempt")
        rows.append({"activity_trace_id":f"{workflow_id}:{identity}","workflow_id":workflow_id,**schedule,**start,**end,"status":end.get("status","UNFINISHED"),"schedule_to_terminal_ms":end["finished_ms"]-schedule["scheduled_ms"] if end else None,"last_attempt_latency_ms":end["finished_ms"]-start["started_ms"] if end and start else None,"queue_latency_ms":start["started_ms"]-schedule["scheduled_ms"] if start and attempt==1 else None,"retry_count":max(0,attempt-1) if attempt is not None else None,"attempt_timing_status":"LAST_ATTEMPT_ONLY_SERVER_FOLDED_RETRIES" if attempt and attempt>1 else "EXACT" if start and end else "INCOMPLETE","timing_source":"TEMPORAL_HISTORY"})
    for row in rows:
        row["workflow_run_id"] = run_id
        if run_id:
            row["activity_trace_id"] = f"{workflow_id}:{run_id}:" + row["activity_trace_id"].rsplit(":", 1)[1]
    return rows


async def fetch(config, dispatches):
    from temporalio.client import Client
    client=await asyncio.wait_for(Client.connect(config.address,namespace=config.namespace),30)
    slots=asyncio.Semaphore(4)
    async def one(dispatch):
        async with slots:
            run_id = dispatch.get("workflow_run_id")
            if not run_id:
                raise RuntimeError("Temporal dispatch is missing its exact workflow run ID")
            handle=client.get_workflow_handle(dispatch["workflow_id"], run_id=run_id)
            description=await asyncio.wait_for(handle.describe(),30)
            if description.run_id != run_id:
                raise RuntimeError("Temporal workflow run ID does not match its database dispatch")
            history=await asyncio.wait_for(handle.fetch_history(),30)
            rows=activity_rows(history,dispatch["workflow_id"],run_id)
            return {**dispatch,"workflow_run_id":description.run_id,"workflow_status":description.status.name,"activities":rows}
    return await asyncio.gather(*(one(d) for d in dispatches))


def effective_workflow_ids(dispatches):
    """Latest non-projection generation; every projection remains required."""
    newest = {}
    required = set()
    for row in dispatches:
        if row["workflow_type"] == "PROJECTION":
            required.add(row["workflow_id"])
        else:
            key = (row.get("tenant_id"), row["workflow_type"], row["aggregate_id"])
            if key not in newest or row.get("generation", 1) > newest[key].get("generation", 1):
                newest[key] = row
    return required | {row["workflow_id"] for row in newest.values()}


def collect(state, tenant_id, directory, *, superseded_event_ids=(), inherited_completed_runs=()):
    """Cache completed workflow histories externally, without native writes."""
    path=Path(directory)/"temporal_history_trace.jsonl"
    def identity(row):
        return (row["workflow_id"], row.get("workflow_run_id"))
    cached={identity(r):r for r in read(path) if r.get("workflow_run_id")}
    with psycopg.connect(state.cfg.event_ledger.dsn,row_factory=dict_row) as conn:
        dispatches=conn.execute("SELECT tenant_id,workflow_id,workflow_run_id,workflow_type,aggregate_id,generation FROM workflow_dispatches WHERE tenant_id=%s AND workflow_id IS NOT NULL ORDER BY workflow_id",(tenant_id,)).fetchall()
    required_ids = effective_workflow_ids(dispatches)
    required_dispatches = [d for d in dispatches if d["workflow_id"] in required_ids
                          and not (d["workflow_type"] == "INGEST" and d["aggregate_id"] in superseded_event_ids)]
    if not superseded_event_ids and not inherited_completed_runs:
        required_dispatches = dispatches
    missing = [d["workflow_id"] for d in required_dispatches if not d.get("workflow_run_id")]
    if missing:
        return {"ready": False, "fatal": True, "missing_run_ids": missing,
                "workflow_statuses": {}, "unfinished_workflows": missing}
    terminal = {"COMPLETED", "FAILED", "TERMINATED", "CANCELED", "TIMED_OUT", "UNAVAILABLE_INHERITED"}
    pending=[d for d in required_dispatches if cached.get(identity(d),{}).get("workflow_status") not in terminal]
    pending = [d for d in pending if not (d["workflow_type"] == "INGEST" and d["aggregate_id"] in superseded_event_ids)]
    inherited_completed_runs = set(inherited_completed_runs)
    async def fetch_continuation():
        if not inherited_completed_runs:
            return await fetch(state.cfg.temporal, pending)
        from temporalio.service import RPCError, RPCStatusCode
        results = []
        # Bounded batches retain fresh exact-run verification. Only an explicit
        # pre-repair COMPLETE ledger allowlist can qualify an expired old run.
        async def one(dispatch):
            try:
                return (await fetch(state.cfg.temporal, [dispatch]))[0]
            except RPCError as error:
                if error.status != RPCStatusCode.NOT_FOUND or identity(dispatch) not in inherited_completed_runs:
                    raise
                return {**dispatch, "workflow_status": "UNAVAILABLE_INHERITED", "activities": [],
                        "timing_source": "UNAVAILABLE_EXPIRED_TEMPORAL_HISTORY",
                        "completion_source": "PRE_REPAIR_TERMINAL_CANONICAL_LEDGER"}
        for start in range(0, len(pending), 4):
            results.extend(await asyncio.gather(*(one(d) for d in pending[start:start+4])))
        return results
    for record in asyncio.run(fetch_continuation()) if pending else []:
        if record["workflow_status"] in terminal:
            append(path,record)
        cached[identity(record)]=record
    statuses={identity(d):cached.get(identity(d),{}).get("workflow_status", "SUPERSEDED_NOT_FETCHED") for d in dispatches}
    counts=defaultdict(int)
    for status in statuses.values():
        counts[status]+=1
    latest = {}
    required = {identity(d) for d in dispatches if d["workflow_type"] == "PROJECTION"}
    for dispatch in dispatches:
        if dispatch["workflow_type"] == "INGEST" and dispatch["aggregate_id"] in superseded_event_ids:
            continue
        if dispatch["workflow_type"] != "PROJECTION":
            key = (dispatch["tenant_id"], dispatch["workflow_type"], dispatch["aggregate_id"])
            if key not in latest or dispatch["generation"] > latest[key]["generation"]:
                latest[key] = dispatch
    required.update(identity(d) for d in latest.values())
    effective = {key: status for key, status in statuses.items() if key in required}
    return {"workflow_statuses":dict(counts),
            "superseded_workflow_ids":sorted({key[0] for key in set(statuses)-required}),
            "workflow_runs": [{"workflow_id": key[0], "workflow_run_id": key[1], "status": status}
                              for key, status in statuses.items()],
            "ready":all(s=="COMPLETED" or (s=="UNAVAILABLE_INHERITED" and key in inherited_completed_runs) for key,s in effective.items()),
            "fatal":any(s in {"FAILED","TERMINATED","CANCELED","TIMED_OUT"} for s in effective.values()),
            "inherited_history_unavailable": [key[0] for key,status in effective.items() if status=="UNAVAILABLE_INHERITED"],
            "unfinished_workflows":[key[0] for key,status in effective.items() if status!="COMPLETED" and not (status=="UNAVAILABLE_INHERITED" and key in inherited_completed_runs)]}
