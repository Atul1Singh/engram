"""Role-preserving native ingestion and conservative session provenance."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from benchmarks.lifecycle.adapter import manager_for, session_id, use_tenant
from benchmarks.lifecycle.ledger import append, digest, read
from benchmarks.lifecycle.observer import Trace, capture


def pairs(messages):
    index = 0
    while index < len(messages):
        message = messages[index]
        if (
            message.role == "user"
            and index + 1 < len(messages)
            and messages[index + 1].role == "assistant"
        ):
            yield message, messages[index + 1]
            index += 2
        else:
            yield (message, None) if message.role == "user" else (None, message)
            index += 1


def native_index(message):
    return message.index * 2 + (message.role == "assistant")


def ingest_session(state, history, session, directory, progress):
    from benchmarks.lifecycle.preflight import check_provider_access
    from engram.api.app import ingest
    from engram.api.schemas import IngestRequest, TurnContent, TurnPair
    from engram.session.manager import SessionState, Turn, compact_session

    tid = use_tenant(state, history.id)
    sid = session_id(history.id, session)
    manager = manager_for(state)
    payload = state.control_plane.get_session_state(sid, tenant_id=tid)
    current = SessionState.from_payload(payload) if payload else SessionState(sid)
    path = Path(directory) / "provenance" / f"{history.id}.jsonl"
    records = {r["unit_id"]: r for r in read(path) if r["conversation_id"] == history.id}
    messages = [t for t in history.turns if t.session == session]
    for user, assistant in pairs(messages):
        check_provider_access(directory)
        originals = [m for m in (user, assistant) if m is not None]
        first = originals[0]
        unit = f"{history.id}:{session}:{first.index}"
        content_hash = digest([(m.role, m.content, native_index(m)) for m in originals])
        persisted = max((t.turn_idx for t in current.turns), default=-1)
        additions = [
            Turn(m.role, m.content, m.timestamp, native_index(m), canonical_ingested=True)
            for m in originals
        ]
        request_state = replace(
            current, turns=[*current.turns, *[t for t in additions if t.turn_idx > persisted]]
        )

        def content(message, fallback_idx, timestamp=first.timestamp):
            return TurnContent(
                content=message.content if message else "",
                timestamp=timestamp,
                turn_idx=native_index(message) if message else fallback_idx,
            )

        req = IngestRequest(
            idempotency_key=f"longmemeval:{unit}",
            source="longmemeval",
            session_id=sid,
            session_context=request_state.render(max_turns=10),
            session_summary=current.compacted,
            turn_pair=TurnPair(
                user=content(user, first.index * 2),
                assistant=content(assistant, first.index * 2 + 1),
            ),
        )
        with capture(Trace(f"ingest:{unit}", component="ingestion")) as trace:
            prior = records.get(unit)
            event = (
                state.control_plane.get_event(prior["event_id"], tenant_id=tid) if prior else None
            )
            if prior and event is None:
                raise RuntimeError("Accepted event is missing from the ingestion ledger")
            if prior and prior["content_sha256"] != content_hash:
                raise RuntimeError("Ingestion content changed during resume")
            if event:
                event_payload = event["payload"]
                if isinstance(event_payload, str):
                    event_payload = json.loads(event_payload)
                if event["session_id"] != sid or event_payload[
                    "turn_pair"
                ] != req.turn_pair.model_dump(mode="json"):
                    raise RuntimeError("Accepted event differs from source history")
                accepted = {"event_id": prior["event_id"], "resumed": True}
            else:
                accepted = json.loads(ingest(req).body)
            trace.emit("accepted", **accepted, session_id=sid, tenant_id=tid)
            if prior is None:
                record = {
                    "unit_id": unit,
                    "conversation_id": history.id,
                    "question_id": history.raw["question_id"],
                    "session": session,
                    "session_id": sid,
                    "original_session_id": first.original_session_id,
                    "event_id": accepted["event_id"],
                    "content_sha256": content_hash,
                    "messages": [
                        {
                            "source_id": m.dia_id,
                            "index": m.index,
                            "role": m.role,
                            "turn_idx": native_index(m),
                        }
                        for m in originals
                    ],
                }
                append(path, record)
                records[unit] = record
            # Compaction may have removed earlier accepted turns. Never rebuild them.
            for turn in additions:
                if turn.turn_idx > persisted:
                    current.turns.append(turn)
            manager._persist(current)
            if manager.needs_compaction(current):
                trace.stage = "SESSION_COMPACTION"
                compact_session(manager, current, state.core, state.control_plane, tenant_id=tid)
            append(Path(directory) / "ingestion_trace.jsonl", trace.to_dict())
        progress.update(
            phase="ingestion",
            conversation=history.id,
            checkpoint=session,
            current_question=history.raw["question_id"],
            session_completed=first.index + len(originals),
            session_expected=len(messages),
        )
    return current


class Provenance:
    def __init__(self, snapshot, records, history):
        self.history = history
        self.events = {
            r["event_id"]: r["original_session_id"]
            for r in records
            if r["conversation_id"] == history.id
        }
        # Explicit reprocessing retains the same original message identity.
        for event in snapshot["postgres"].get("events", []):
            payload = event.get("payload") or {}
            if isinstance(payload, str):
                payload = json.loads(payload)
            root = (payload.get("_reprocess") or {}).get("root_event_id")
            if root in self.events:
                self.events[event["event_id"]] = self.events[root]
        self.sessions = {
            session_id(history.id, m.session): m.original_session_id for m in history.turns
        }
        self.turns = {
            (session_id(history.id, m.session), native_index(m), m.role): m.dia_id
            for m in history.turns
        }
        pg = snapshot["postgres"]
        self.claims = {str(r["id"]): r for r in pg.get("memory_claims", [])}
        self.nodes = {str(r["id"]): r for r in pg.get("memory_nodes", [])}
        self.versions = {str(r["id"]): r for r in pg.get("memory_versions", [])}
        self.evidence = pg.get("memory_evidence", [])

    def row(self, row):
        if not isinstance(row, dict):
            from benchmarks.lifecycle.ledger import safe

            row = safe(row)
        if row.get("session_id"):
            sid = self.sessions.get(row["session_id"])
            return ([sid] if sid else []), bool(sid)
        if row.get("event_id"):
            sid = self.events.get(row["event_id"])
            return ([sid] if sid else []), bool(sid)
        claim = self.claims.get(str(row.get("claim_id")))
        sources = []
        if claim:
            sources = [
                claim.get("source_event_id"),
                *[
                    e.get("source_event_id")
                    for e in self.evidence
                    if str(e.get("claim_id")) == str(claim["id"])
                ],
            ]
        else:
            node = self.nodes.get(str(row.get("memory_id")), {})
            version = self.versions.get(
                str(row.get("version_id") or node.get("current_version_id")), {}
            )
            sources = [version.get("source_event_id")]
        sources = [source for source in sources if source]
        return list(
            dict.fromkeys(self.events[source] for source in sources if source in self.events)
        ), bool(sources) and all(source in self.events for source in sources)

    def rows(self, rows):
        ids, exact = [], True
        for row in rows:
            found, known = self.row(row)
            ids.extend(found)
            exact = exact and known and len(found) <= 1
        return list(dict.fromkeys(ids)), exact

    def context(self, context):
        ids, turns, exact = [], [], True
        sources = context.get("sources", [])
        for source in sources:
            found, known = self.row(source)
            ids.extend(found)
            exact = exact and known
            key = (source.get("session_id"), source.get("turn_idx"), source.get("role"))
            if source.get("source_type") == "session_turn" and key in self.turns:
                turns.append(self.turns[key])
        return list(dict.fromkeys(ids)), list(dict.fromkeys(turns)), bool(sources) and exact
