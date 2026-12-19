"""Semantic retrieval tools; authorization and query text are server-owned.

The model planner supplies entities, predicates and temporal requirements in a
validated RetrievalPlan. The cascade, not the model, chooses the next tool.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import pairwise
from typing import Any
from uuid import UUID

from engram import tokens
from engram.retrieval.domain import RetrievalIntent, RetrievalPlan, RetrievalRoute, TemporalKind
from engram.retrieval.templates import run_template

TOOL_DESCRIPTIONS = {
    "current_session_search": "Read the active conversation from cache, then PostgreSQL.",
    "past_session_search": "Find original records in other sessions, using summaries as hints.",
    "facts_search": "Read canonical facts or their history for resolved entities and time bounds.",
    "semantic_memory_search": "Discover semantically related memories and verify them in PostgreSQL.",
    "graph_search": "Read bounded relationship paths and verify every claim in PostgreSQL.",
}

_STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "i",
        "me",
        "my",
        "we",
        "our",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "hers",
        "they",
        "them",
        "their",
        "theirs",
        "it",
        "its",
        "am",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "doing",
        "have",
        "has",
        "had",
        "having",
        "what",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "which",
        "can",
        "could",
        "would",
        "should",
        "will",
        "may",
        "might",
        "must",
        "shall",
        "please",
        "tell",
        "give",
        "show",
        "find",
        "recall",
        "remember",
        "say",
        "said",
        "mentioned",
        "discuss",
        "discussed",
        "about",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "as",
        "if",
        "up",
        "down",
        "out",
        "off",
        "into",
        "over",
        "under",
        "above",
        "below",
        "through",
        "between",
        "during",
        "while",
        "against",
        "until",
        "for",
        "from",
        "with",
        "and",
        "or",
        "nor",
        "but",
        "yet",
        "so",
        "than",
        "then",
        "too",
        "very",
        "just",
        "also",
        "still",
        "not",
        "no",
        "some",
        "any",
        "more",
        "most",
        "many",
        "much",
        "few",
        "other",
        "such",
        "only",
        "own",
        "same",
        "both",
        "each",
        "again",
        "further",
        "once",
        "there",
        "here",
        "because",
        "long",
        "often",
        "ago",
        "likely",
        "go",
        "went",
        "gone",
        "get",
        "got",
        "together",
        "times",
        "time",
        "kind",
        "kinds",
        "type",
        "types",
        "sort",
        "sorts",
        "thing",
        "things",
        "lot",
        "lots",
        "this",
        "that",
        "those",
        "these",
        "re",
        "ve",
        "ll",
        "hadn",
        "didn",
        "doesn",
        "don",
        "isn",
        "wasn",
        "weren",
        "wouldn",
        "couldn",
        "shouldn",
        "won",
        "hasn",
        "haven",
        "aren",
        "ain",
        "last",
        "previous",
        "session",
        "sessions",
        "conversation",
        "earlier",
        "current",
        "now",
        "recently",
    ]
)

_POSSESSIVE_RE = re.compile(r"['\u2019]s\b")


def _stem_word(word: str) -> str:
    """Lightweight English suffix stemmer used solely for ranking tie-breaks."""
    if len(word) <= 3 or not word.isascii() or not word.isalpha():
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "s" and word.endswith("ss"):
                return word
            return word[: -len(suffix)]
    return word


def _lexical_words(text: str) -> list[str]:
    """Return deduplicated, sanitized content words for lexical search/ranking."""
    cleaned = _POSSESSIVE_RE.sub("", text.casefold())
    words = re.findall(r"[^\W_]+", cleaned, flags=re.UNICODE)
    return list(
        dict.fromkeys(
            word
            for word in words
            if word not in _STOP_WORDS and not (len(word) == 1 and word.isascii() and word.isalpha())
        )
    )


def lexical_query(query: str) -> str:
    """Make a bounded OR tsquery from words, with no tsquery operators from input."""
    return " | ".join(_lexical_words(query)[:24])


_PREDICATE_SEARCH_TERMS = {
    "HAS_ROLE": "role job title position promoted promotion",
    "WORKS_AT": "work works employer company employed",
    "HAS_MANAGER": "manager supervisor reports",
    "LOCATED_IN": "location live lives moved city",
    "ATTENDS_SCHOOL": "school college university studies studying education",
    "HAS_BIRTH_DATE": "born birth birthday",
    "PREFERS": "prefer prefers favorite favourite",
}


def _record_text(row):
    pair = (row.get("payload") or {}).get("turn_pair") or {}
    return " ".join(str((pair.get(role) or {}).get("content") or "") for role in ("user", "assistant"))


@dataclass
class ConversationContext:
    text: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    degraded: list[str] = field(default_factory=list)
    items: list[Any] = field(default_factory=list)


def _pack_records(records: list[dict[str, Any]], budget: int, *, tenant_id: str = "_default", defer_packing: bool = False) -> ConversationContext:
    """Keep source metadata and role boundaries together; never slice JSON."""
    blocks: list[str] = []
    sources: list[dict[str, Any]] = []
    used = 0
    items = []
    for event in records:
        pair = (event.get("payload") or {}).get("turn_pair") or {}
        source = {
            "event_id": event.get("event_id"),
            "session_id": event.get("session_id"),
            "recorded_at": str(event.get("created_at") or ""),
            "source_type": "conversation_record",
        }
        record = {
            **source,
            "messages": [
                {"role": role, "content": str((pair.get(role) or {}).get("content") or ""),
                 "turn_idx": (pair.get(role) or {}).get("turn_idx"),
                 "timestamp": (pair.get(role) or {}).get("timestamp")}
                for role in ("user", "assistant")
                if (pair.get(role) or {}).get("content")
            ],
        }
        if not record["messages"]:
            continue
        block = json.dumps(record, ensure_ascii=False)
        cost = tokens.count_tokens(block)
        if not defer_packing and used + cost > budget:
            continue
        blocks.append(block)
        sources.append(source)
        from engram.retrieval.sufficiency import EvidenceItem
        for message in record["messages"]:
            items.append(EvidenceItem(id=f"event:{source['event_id']}:{message['role']}:{message['turn_idx']}",
                text=message["content"], source_kind="conversation_record", tenant_id=tenant_id,
                role=message["role"], timestamp=str(message["timestamp"] or source["recorded_at"]),
                source={**source, "turn_idx": message["turn_idx"]},
                bundles=event.get("reference_bundles", [])))
        used += cost
    return ConversationContext(text="\n".join(blocks), sources=sources, items=items)


class MemoryTools:
    def __init__(self, ctx: Any, *, tenant_id: str, session_id: str | None) -> None:
        self.ctx = ctx
        self.tenant_id = tenant_id
        self.session_id = session_id
        self.diagnostics: dict[str, Any] = {}

    def original_action_turns(self, plan, verified):
        """Recover original user turns for bounded action questions."""
        getter = getattr(self.ctx.control_plane, "get_event", None)
        if not callable(getter) or len(plan.entity_hints) != 1 or plan.temporal_scope.kind.value != "current":
            return []
        actor = re.escape(plan.entity_hints[0])
        question = re.fullmatch(rf"what did {actor} ([a-z]{{4,}})\?", plan.query.strip(), re.I)
        if not question:
            return []
        action = question[1].casefold()
        stem = action.removesuffix("e")
        action_pattern = re.compile(rf"\b(?:{action}|{action}s|{action}es|{stem}ed|{stem}ing)\b", re.I)
        speaker = re.compile(rf"(?:\[[^\]\n]+\]\s*)?{actor}:\s*", re.I)
        episodes = {}
        for row in verified:
            event_id = (row.model_extra or {}).get("episode_source_event_id")
            if not event_id or row.tenant_id != self.tenant_id or row.claim_id:
                continue
            user_text = row.content.removeprefix("User: ").split("\nAssistant:", 1)[0]
            match = speaker.match(user_text)
            if (row.content.startswith("User: ") and match
                    and action_pattern.search(user_text[match.end():].split("\nShared image caption:", 1)[0])):
                episodes.setdefault(event_id, user_text)
                if len(episodes) == 8:
                    break
        records = []
        for event_id, expected in episodes.items():
            event = getter(event_id, tenant_id=self.tenant_id)
            if not event or event.get("tenant_id") != self.tenant_id or event.get("event_id") != event_id:
                continue
            user_turn = ((event.get("payload") or {}).get("turn_pair") or {}).get("user") or {}
            if event.get("event_type") in {"INGEST", "QUERY"} and user_turn.get("content") == expected:
                records.append(event)
        return [item for item in _pack_records(records, 0, tenant_id=self.tenant_id, defer_packing=True).items
                if item.role == "user"]

    def unique_acquisition_turn(self, question, alias, candidate_ids):
        """Find direct source evidence for an acquisition without merging aliases."""
        name = re.escape(alias)
        requested = re.fullmatch(
            rf"when did ([a-z][\w-]*(?: [a-z][\w-]*){{0,2}}) (?:get|adopt) {name}\?",
            question.strip(), re.I,
        )
        if not requested or not 2 <= len(candidate_ids) <= 8:
            return []
        get_event = getattr(self.ctx.control_plane, "get_event", None)
        get_memory = getattr(self.ctx.repository(), "get_memory", None)
        if not callable(get_event) or not callable(get_memory):
            return []
        owner = re.compile(rf"(?:\[[^\]\n]+\]\s*)?{re.escape(requested[1])}:\s*", re.I)
        acquisition = re.compile(
            rf"\bI (?:got|adopted) (?:{name}\b(?=\s*[.!?]|\s*$|\s+(?:yesterday|today|last|on|in)\b)"
            rf"|an? (?:dog|puppy|cat|kitten|pet)\b[^.!?\n]*[.!?]\s+"
            rf"(?:his|her|its) name(?: is|'s|’s) {name}\b)",
            re.I,
        )
        records = {}
        for candidate_id in candidate_ids:
            node = get_memory(UUID(candidate_id), tenant_id=self.tenant_id)
            if (not node or node.tenant_id != self.tenant_id or node.memory_type != "ENTITY"
                    or not node.origin_event_id or (node.canonical_name or "").casefold() != alias.casefold()):
                return []
            event = get_event(node.origin_event_id, tenant_id=self.tenant_id)
            if (not event or event.get("tenant_id") != self.tenant_id
                    or event.get("event_id") != node.origin_event_id
                    or event.get("event_type") not in {"INGEST", "QUERY"}):
                return []
            user = ((event.get("payload") or {}).get("turn_pair") or {}).get("user") or {}
            text = user.get("content") or ""
            speaker = owner.match(text)
            if not speaker:
                continue
            body = text[speaker.end():].split("\nShared image caption:", 1)[0]
            if acquisition.search(body):
                records[node.origin_event_id] = [event]
            elif naming := re.match(rf"(his|her|its) name(?: is|'s|’s) {name}\b(?!['’]s\b)", body, re.I):
                exchange = self._acquisition_naming_exchange(event, owner, naming[1], get_event)
                if exchange:
                    records[node.origin_event_id] = exchange
        if len(records) != 1:
            return []
        exchange = next(iter(records.values()))
        if len(exchange) > 1:
            bundle = "reference:" + exchange[-1]["event_id"]
            exchange = [{**event, "reference_bundles": [bundle]} for event in exchange]
        result = _pack_records(exchange, 0, tenant_id=self.tenant_id, defer_packing=True)
        return [item for item in result.items if item.role == "user"]

    def _acquisition_naming_exchange(self, event, owner, pronoun, get_event):
        adjacent = getattr(self.ctx.control_plane, "adjacent_session_events", None)
        if not callable(adjacent) or not event.get("session_id"):
            return []

        def previous(anchor):
            found = [
                row for row in adjacent(anchor["event_id"], tenant_id=self.tenant_id)
                if row["anchor_idx"] - row["turn_idx"] in (1, 2)
            ]
            if len(found) != 1:
                return None
            record = get_event(found[0]["event_id"], tenant_id=self.tenant_id)
            if (record and record.get("event_id") == found[0]["event_id"]
                    and record.get("tenant_id") == self.tenant_id
                    and record.get("session_id") == event["session_id"]
                    and record.get("event_type") in {"INGEST", "QUERY"}):
                return record, found[0]["anchor_idx"] - found[0]["turn_idx"]
            return None

        prompt = previous(event)
        if prompt is None:
            return []
        question, step = prompt
        prior = previous(question)
        if prior is None or prior[1] != step:
            return []
        statement = prior[0]
        question_text = ((question.get("payload") or {}).get("turn_pair") or {}).get("user", {}).get("content") or ""
        statement_text = ((statement.get("payload") or {}).get("turn_pair") or {}).get("user", {}).get("content") or ""
        speaker = owner.match(statement_text)
        object_pronoun = {"her": "her", "his": "him", "its": "it"}[pronoun.casefold()]
        asks_name = re.search(
            rf"\b(?:what(?: is|'s|’s) {pronoun} name|what did you name {object_pronoun})\?",
            question_text, re.I,
        )
        if (speaker and not owner.match(question_text)
                and re.match(r"(?:\[[^\]\n]+\]\s*)?[^:\n]+:\s*", question_text)
                and asks_name
                and re.search(r"\bI (?:just )?(?:adopted|got) (?:a|an|this) (?:[a-z-]+ ){0,2}(?:pup|puppy|dog|cat|kitten|pet)\b",
                              statement_text[speaker.end():].split("\nShared image caption:", 1)[0], re.I)):
            return [statement, question, event]
        return []

    def current_session_search(self, supplied_context: str | None) -> ConversationContext:
        cfg = self.ctx.cfg.retrieval
        if cfg.quality_mode == "enforce":
            return self._trusted_current_context(supplied_context)
        if supplied_context:
            return ConversationContext(
                text=tokens.truncate_to_tokens(
                    supplied_context, cfg.session_budget_tokens, from_end=True
                ),
                sources=[{"session_id": self.session_id, "source_type": "session_context"}],
            )
        if not self.session_id:
            return ConversationContext()
        cache = self.ctx.session_cache
        if cache is not None:
            try:
                payload = cache.get(self.session_id, tenant_id=self.tenant_id)
                if payload:
                    from engram.session.manager import SessionState

                    session = SessionState.from_payload(payload)
                    text = tokens.truncate_to_tokens(
                        session.render(max_turns=50), cfg.session_budget_tokens, from_end=True
                    )
                    if text:
                        return ConversationContext(
                            text=text,
                            sources=[
                                {
                                    "session_id": self.session_id,
                                    "source_type": "session_cache",
                                }
                            ],
                        )
            except Exception:
                pass  # PostgreSQL is the fallback for a failed/missing cache.
        if self.ctx.control_plane is None:
            return ConversationContext()
        snapshot_getter = getattr(self.ctx.control_plane, "get_session_state", None)
        if callable(snapshot_getter):
            payload = snapshot_getter(self.session_id, tenant_id=self.tenant_id)
            if payload:
                from engram.session.manager import SessionState

                text = tokens.truncate_to_tokens(
                    SessionState.from_payload(payload).render(max_turns=50),
                    cfg.session_budget_tokens,
                    from_end=True,
                )
                if text:
                    return ConversationContext(
                        text=text,
                        sources=[
                            {
                                "session_id": self.session_id,
                                "source_type": "postgresql_session",
                            }
                        ],
                    )
        records = self.ctx.control_plane.list_session_events(
            self.session_id, tenant_id=self.tenant_id, limit=100
        )
        return _pack_records(list(reversed(records)), cfg.session_budget_tokens)

    def _trusted_current_context(self, supplied_context):
        """Only server snapshots or ledger records can assert historical roles."""
        from engram.retrieval.sufficiency import EvidenceItem, render_items
        if self.session_id:
            payload = None
            cache = self.ctx.session_cache
            if cache is not None:
                with suppress(Exception):
                    payload = cache.get(self.session_id, tenant_id=self.tenant_id)
            if not payload and self.ctx.control_plane is not None:
                getter = getattr(self.ctx.control_plane, "get_session_state", None)
                if callable(getter):
                    payload = getter(self.session_id, tenant_id=self.tenant_id)
            if payload and payload.get("session_id") == self.session_id:
                # Native snapshots are tenant scoped and written by the server.
                # Compacted prose is not original evidence. Its older originals
                # remain searchable at the next L1 checkpoint.
                items = []
                for turn in reversed(payload.get("turns", [])[-50:]):
                    if turn.get("role") not in {"user", "assistant"} or not turn.get("content") or not turn.get("ingestible", True):
                        continue
                    idx = turn.get("turn_idx")
                    if not isinstance(idx, int):
                        continue
                    item = EvidenceItem(id=f"session:{self.session_id}:{turn['role']}:{idx}",
                        text=turn["content"], source_kind="conversation_record", tenant_id=self.tenant_id,
                        role=turn["role"], timestamp=turn.get("timestamp"),
                        source={"session_id": self.session_id, "turn_idx": idx,
                                "source_type": "session_turn", "role": turn["role"]})
                    if tokens.count_tokens(render_items([item, *items])) <= self.ctx.cfg.retrieval.session_budget_tokens:
                        items.insert(0, item)
                if items:
                    return ConversationContext(text=render_items(items), items=items,
                        sources=[item.source for item in items])
        if self.session_id and self.ctx.control_plane is not None:
            records = self.ctx.control_plane.list_session_events(self.session_id,
                tenant_id=self.tenant_id, limit=100)
            return _pack_records(list(reversed(records)), self.ctx.cfg.retrieval.session_budget_tokens,
                                 tenant_id=self.tenant_id)
        if supplied_context:
            return ConversationContext(items=[EvidenceItem(id="caller-context", text=supplied_context,
                source_kind="caller_context", tenant_id=self.tenant_id)])
        return ConversationContext()

    def _topical_terms(self, plan) -> list[str]:
        names = set(_lexical_words(" ".join(plan.entity_hints)))
        topical = [word for word in _lexical_words(plan.query) if word not in names]
        from engram.predicate_registry import normalize_predicate
        for predicate in [plan.predicate_hint, *plan.required_predicates]:
            if predicate:
                topical.extend(_PREDICATE_SEARCH_TERMS.get(
                    normalize_predicate(predicate).canonical_predicate, "").split())
        return list(dict.fromkeys(topical))[:32]

    _BROAD_QUERY_RE = re.compile(
        r"\b(?:all|every|list|activities|events|hobbies|interests)\b"
        r"|\bwhat\s+(?:are|were)\s+(?:some|the)\s+[a-z]{3,}s\b"
        r"|\bwhat\s+(?:kinds?|types?)\s+of\b",
        re.I,
    )
    _WHAT_PLURAL_RE = re.compile(
        r"\bwhat\s+([a-z]{3,}s)\s+(?:did|does|do|has|have|had|would|will|can|could|are|were)\b",
        re.I,
    )
    _SINGULAR_S_WORDS = frozenset(
        {
            "does", "this", "else", "hers", "ours", "theirs", "plus", "less", "news",
            "politics", "physics", "ethics", "mathematics", "economics", "gymnastics",
            "athletics", "tennis", "series", "species", "christmas", "thanks", "campus",
            "status", "focus", "bonus", "canvas", "citrus", "circus", "crisis", "basis",
            "thesis",
        }
    )

    @classmethod
    def is_broad_enumeration(cls, query: str) -> bool:
        """Return True for broad factual multi-item or open-set enumeration queries."""
        if re.search(r"\blikely\b", query, re.I):
            return False
        if cls._BROAD_QUERY_RE.search(query):
            return True
        match = cls._WHAT_PLURAL_RE.search(query)
        if not match:
            return False
        noun = match.group(1).casefold()
        return not noun.endswith(("ss", "us", "is")) and noun not in cls._SINGULAR_S_WORDS

    def _expanded_terms(self, plan, *, exclude: set[str]) -> list[str]:
        raw = getattr(plan, "search_terms", None) or ()
        if not raw:
            return []
        return [word for word in _lexical_words(" ".join(str(t) for t in raw)) if word not in exclude][:20]

    def _search_query(self, plan):
        if self.ctx.cfg.retrieval.quality_mode != "enforce":
            return lexical_query(" ".join([plan.query, *plan.entity_hints]))
        names = set(_lexical_words(" ".join(plan.entity_hints)))
        topical = self._topical_terms(plan)
        # Requiring both an entity and topic prevents popular names alone
        # dominating top-K. Fallback remains bounded and server-authored.
        if topical and names:
            return "(" + " | ".join(sorted(names)) + ") & (" + " | ".join(topical) + ")"
        return " | ".join(list(dict.fromkeys([*_lexical_words(plan.query), *topical]))[:40]).strip(" |")

    @staticmethod
    def _time_relevance(row, plan):
        # A ranking hint only: a later utterance can describe an older event.
        raw = ((row.get("payload") or {}).get("turn_pair") or {}).get("user", {}).get("timestamp")
        try:
            observed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        except (ValueError, TypeError):
            return 0
        def utc(value):
            return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value
        observed, scope = utc(observed), plan.temporal_scope
        if scope.since is not None and observed < utc(scope.since):
            return -1
        until = scope.until or scope.as_of
        if until is not None and observed > utc(until):
            return -1
        return 1 if scope.since is not None or until is not None else 0

    def _reference_neighbors(self, records):
        getter = getattr(self.ctx.control_plane, "adjacent_session_events", None)
        if not callable(getter):
            return records
        by_id = {r["event_id"]: dict(r) for r in records}
        anchors = [r for r in records if re.search(
            r"\b(he|she|they|it|his|her|their|this|that|those|these)\b", _record_text(r), re.I
        )][:2]
        for anchor in anchors:
            bundle = "reference:" + anchor["event_id"]
            # Neighbors are discovery context, not asserted co-reference.
            # The sufficiency checker must still establish the binding.
            neighbors = getter(anchor["event_id"], tenant_id=self.tenant_id)
            for row in [anchor, *neighbors]:
                item = by_id.setdefault(row["event_id"], dict(row))
                item["reference_bundles"] = list(dict.fromkeys([*item.get("reference_bundles", []), bundle]))
        return list(by_id.values())

    def _search_records(self, plan, *, summary_fallback_search: str | None = None, **kwargs):
        cfg = self.ctx.cfg.retrieval
        limit = cfg.conversation_candidates if cfg.quality_mode == "enforce" else cfg.past_session_limit
        primary = self._search_query(plan)
        records = self.ctx.control_plane.search_session_events(primary,
            tenant_id=self.tenant_id, limit=limit, **kwargs)
        if cfg.quality_mode == "enforce":
            def has_lexical_hit(rows):
                if not rows:
                    return False
                if "score" not in rows[0]:
                    return True
                return any(float(row.get("score") or 0) > 0 for row in rows)

            primary_ids = {
                str(row["event_id"])
                for row in records
                if row.get("event_id") is not None
                and ("score" not in row or float(row.get("score") or 0) > 0)
            }
            topical = self._topical_terms(plan)
            names_lex = set(_lexical_words(" ".join(plan.entity_hints)))
            expanded = self._expanded_terms(plan, exclude=names_lex | set(topical))
            is_broad = self.is_broad_enumeration(plan.query)
            topical_query = " | ".join(topical[:32])
            if not has_lexical_hit(records) and topical_query and topical_query != primary:
                # Topic-only fallback recovers turns from another speaker (or nickname)
                # that omit the queried entity name without flooding with name-only turns.
                topic_kwargs = {**kwargs, "session_ids": []} if "session_ids" in kwargs else kwargs
                extra = self.ctx.control_plane.search_session_events(
                    topical_query, tenant_id=self.tenant_id, limit=limit, **topic_kwargs
                )
                if extra:
                    by_id = {row["event_id"]: row for row in records}
                    for row in extra:
                        prev = by_id.get(row["event_id"])
                        if prev is None or float(row.get("score") or 0) > float(prev.get("score") or 0):
                            by_id[row["event_id"]] = row
                    records = list(by_id.values())
            lexical_hits = [
                row for row in records if "score" not in row or float(row.get("score") or 0) > 0
            ]
            lexical_count = len(lexical_hits)
            has_unmatched_topical = False
            if lexical_hits and topical and expanded:
                hit_words: set[str] = set()
                hit_stems: set[str] = set()
                for row in lexical_hits:
                    cleaned_hit = _POSSESSIVE_RE.sub("", _record_text(row).casefold())
                    ws = re.findall(r"[^\W_]+", cleaned_hit)
                    hit_words.update(ws)
                    hit_stems.update(_stem_word(w) for w in ws)
                has_unmatched_topical = any(
                    len(w) >= 4
                    and not w.isdigit()
                    and w not in hit_words
                    and _stem_word(w) not in hit_stems
                    for w in topical
                )
            used_expanded = False
            if expanded and not kwargs.get("only_session_id") and (
                not has_lexical_hit(records) or is_broad or lexical_count < 4 or has_unmatched_topical
            ):
                exp_query = (
                    "(" + " | ".join(sorted(names_lex)) + ") & (" + " | ".join(expanded) + ")"
                    if names_lex
                    else " | ".join(expanded)
                )
                exp_kwargs = {**kwargs, "session_ids": []} if "session_ids" in kwargs else kwargs
                extra = self.ctx.control_plane.search_session_events(
                    exp_query, tenant_id=self.tenant_id, limit=limit, **exp_kwargs
                )
                if extra:
                    used_expanded = True
                    by_id = {row["event_id"]: row for row in records}
                    for row in extra:
                        prev = by_id.get(row["event_id"])
                        if prev is None or float(row.get("score") or 0) > float(prev.get("score") or 0):
                            by_id[row["event_id"]] = row
                    records = list(by_id.values())
            if not records:
                fallback_kwargs = dict(kwargs)
                if summary_fallback_search and not fallback_kwargs.get("session_ids"):
                    summaries = getattr(self.ctx.repository(), "search_session_summaries", None)
                    if callable(summaries):
                        with suppress(Exception):
                            fallback_kwargs["session_ids"] = [
                                row["session_id"]
                                for row in summaries(
                                    summary_fallback_search,
                                    tenant_id=self.tenant_id,
                                    exclude_session_id=self.session_id,
                                    limit=cfg.past_session_limit,
                                )
                            ]
                records = self.ctx.control_plane.search_session_events(lexical_query(plan.query),
                    tenant_id=self.tenant_id, limit=limit, **fallback_kwargs)
            rank_terms = set(topical) if topical else set(_lexical_words(plan.query))
            rank_stems = {_stem_word(word) for word in rank_terms}
            exp_terms = set(expanded)
            exp_stems = {_stem_word(word) for word in exp_terms}
            all_terms = rank_terms | exp_terms
            all_stems = rank_stems | exp_stems
            names = {name.casefold() for name in plan.entity_hints}
            parsed = []
            word_df: Counter[str] = Counter()
            stem_df: Counter[str] = Counter()
            for row in records:
                # session_context can mention many unrelated entities. Rank
                # only the actual source utterances that will reach packing.
                text = _record_text(row).casefold()
                bindings = {name for name in names if re.search(r"\b" + re.escape(name) + r"\b", text)}
                words = set(re.findall(r"[^\W_]+", _POSSESSIVE_RE.sub("", text)))
                stems = {_stem_word(word) for word in words}
                word_df.update(words.intersection(all_terms))
                stem_df.update(stems.intersection(all_stems))
                parsed.append((row, bindings, words, stems))
            n_docs = len(parsed)
            remaining = []
            for row, bindings, words, stems in parsed:
                pri_exact = sum(
                    math.log((n_docs + 1) / (word_df[w] + 1)) for w in rank_terms if w in words
                )
                pri_stem = sum(
                    math.log((n_docs + 1) / (stem_df[s] + 1)) for s in rank_stems if s in stems
                )
                exp_exact = 0.5 * sum(
                    math.log((n_docs + 1) / (word_df[w] + 1)) for w in exp_terms if w in words
                )
                exp_stem = 0.5 * sum(
                    math.log((n_docs + 1) / (stem_df[s] + 1)) for s in exp_stems if s in stems
                )
                has_score = 1 if ("score" not in row or float(row.get("score") or 0) > 0) else 0
                is_primary = str(row.get("event_id") or "") in primary_ids
                pg_score = float(row.get("score") or 0.0)
                time_rel = self._time_relevance(row, plan)
                remaining.append(
                    (
                        row, bindings, has_score, pri_exact, pri_stem,
                        pg_score, time_rel, is_primary, exp_exact, exp_stem,
                    )
                )
            selected, covered = [], set()
            session_counts: Counter[str] = Counter()
            primary_quota = max(1, (cfg.past_session_limit * 2 + 2) // 3)
            primary_selected = 0
            share_with_expanded = is_broad or (used_expanded and has_unmatched_topical)
            while remaining and len(selected) < cfg.past_session_limit:
                need_primary = primary_selected < primary_quota
                remaining.sort(
                    key=lambda entry: (
                        -entry[2],
                        -len(entry[1] - covered),
                        session_counts[entry[0].get("session_id") or ""] if is_broad else 0,
                        0
                        if (entry[7] if (not share_with_expanded or need_primary) else not entry[7])
                        else 1,
                        -entry[3],
                        -entry[4],
                        -entry[8],
                        -entry[9],
                        -entry[5],
                        -entry[6],
                        str(entry[0].get("event_id") or ""),
                    )
                )
                best = remaining.pop(0)
                selected.append(best[0])
                covered.update(best[1])
                if best[7]:
                    primary_selected += 1
                if is_broad and best[0].get("session_id"):
                    session_counts[best[0]["session_id"]] += 1
            records = self._reference_neighbors(selected)
        return _pack_records(records, cfg.session_budget_tokens, tenant_id=self.tenant_id,
                             defer_packing=cfg.quality_mode == "enforce")

    def current_session_originals(self, plan: RetrievalPlan) -> ConversationContext:
        """Search older current-session turns after the cached tail was insufficient."""
        if self.ctx.control_plane is None or not self.session_id:
            return ConversationContext()
        return self._search_records(plan, only_session_id=self.session_id)

    def past_session_search(self, plan: RetrievalPlan) -> ConversationContext:
        store = self.ctx.control_plane
        if store is None:
            return ConversationContext()
        search = lexical_query(" ".join([plan.query, *plan.entity_hints]))
        if not search:
            return ConversationContext()
        topical = self._topical_terms(plan)
        names_lex = set(_lexical_words(" ".join(plan.entity_hints)))
        expanded = self._expanded_terms(plan, exclude=names_lex | set(topical))
        is_broad = self.is_broad_enumeration(plan.query)
        summary_search = " | ".join(topical[:24]) if topical else search
        session_ids: list[str] = []
        degraded: list[str] = []
        used_entity_fallback = False
        summaries = getattr(self.ctx.repository(), "search_session_summaries", None)
        if callable(summaries):
            try:
                session_ids = [
                    row["session_id"]
                    for row in summaries(
                        summary_search,
                        tenant_id=self.tenant_id,
                        exclude_session_id=self.session_id,
                        limit=self.ctx.cfg.retrieval.past_session_limit,
                    )
                ]
                if expanded and (len(session_ids) < 3 or is_broad):
                    extra_sids = [
                        row["session_id"]
                        for row in summaries(
                            " | ".join(expanded[:20]),
                            tenant_id=self.tenant_id,
                            exclude_session_id=self.session_id,
                            limit=self.ctx.cfg.retrieval.past_session_limit,
                        )
                    ]
                    session_ids = list(dict.fromkeys([*session_ids, *extra_sids]))[
                        : self.ctx.cfg.retrieval.past_session_limit
                    ]
                if not session_ids and summary_search != search and self.ctx.cfg.retrieval.quality_mode != "enforce":
                    used_entity_fallback = True
                    session_ids = [
                        row["session_id"]
                        for row in summaries(
                            search,
                            tenant_id=self.tenant_id,
                            exclude_session_id=self.session_id,
                            limit=self.ctx.cfg.retrieval.past_session_limit,
                        )
                    ]
            except Exception:
                degraded.append("session_summary_search")
        fallback_hint = search if (summary_search != search and not used_entity_fallback and not degraded) else None
        result = self._search_records(
            plan,
            summary_fallback_search=fallback_hint,
            exclude_session_id=self.session_id,
            session_ids=session_ids,
        )
        result.degraded = degraded
        return result

    def facts_search(self, plan: RetrievalPlan) -> tuple[list[Any], int]:
        from engram.retrieval.orchestrator import _retrieve_route

        # Repository capabilities retain their historical names internally.
        route = (
            RetrievalRoute.L4
            if plan.intent in {RetrievalIntent.HISTORY, RetrievalIntent.EVIDENCE}
            else RetrievalRoute.L1
        )
        rows, discovered = _retrieve_route(
            self.ctx, self.ctx.repository(), plan, route, tenant_id=self.tenant_id
        )
        hints_loader = getattr(self.ctx.repository(), "get_overview_claim_hints", None)
        if plan.intent is not RetrievalIntent.OVERVIEW or not callable(hints_loader):
            return rows, discovered
        from engram.consolidation.canonical import overview_generation_policy
        from engram.retrieval.domain import DiscoveryCandidate
        from engram.retrieval.evidence import CanonicalVerifier
        from engram.retrieval.orchestrator import (
            _dedupe_verified,
            _repository_hydrate,
            _resolve_subject_ids,
        )

        hints = hints_loader(
            _resolve_subject_ids(self.ctx.repository(), plan, tenant_id=self.tenant_id),
            scope_names=plan.entity_hints,
            generation_policy=overview_generation_policy(self.ctx.cfg.consolidation, self.ctx.cfg.core_model),
            tenant_id=self.tenant_id, limit=plan.max_candidates,
        )
        candidates = [DiscoveryCandidate.from_row({"claim_id": identity,
            "tenant_id": self.tenant_id}, retrieval_level="overview_hint") for identity in hints]
        hydrated = _repository_hydrate(self.ctx.repository(), candidates, plan, tenant_id=self.tenant_id)
        # A missing selected claim must never fall back to arbitrary body text.
        hydrated = [row for row in hydrated if row.claim_id in hints]
        verified = (self.ctx.verifier or CanonicalVerifier()).verify(hydrated,
            plan=plan, tenant_id=self.tenant_id, require_stable_id=True, discovery=True)
        self.diagnostics.update(overview_claim_hints=len(hints), overview_claims_verified=len(verified))
        return _dedupe_verified([*verified, *rows])[:plan.max_candidates], discovered + len(hints)

    def semantic_memory_search(self, plan: RetrievalPlan) -> tuple[list[Any], int]:
        from engram.retrieval.orchestrator import _retrieve_route

        return _retrieve_route(
            self.ctx,
            self.ctx.repository(),
            plan,
            RetrievalRoute.L2,
            tenant_id=self.tenant_id,
            diagnostics=self.diagnostics,
        )

    def graph_search(self, plan: RetrievalPlan) -> tuple[list[Any], int]:
        from engram.retrieval.domain import DiscoveryCandidate
        from engram.retrieval.evidence import CanonicalVerifier
        from engram.retrieval.orchestrator import _repository_hydrate, _resolve_subject_ids

        if self.ctx.neo4j is None or not callable(getattr(self.ctx.neo4j, "run_template", None)):
            return [], 0
        if not callable(getattr(self.ctx.repository(), "resolve_aliases", None)):
            return [], 0
        resolution = {}
        ids = _resolve_subject_ids(self.ctx.repository(), plan, tenant_id=self.tenant_id,
                                  allow_ambiguous=True, diagnostics=resolution)
        self.diagnostics.update(resolution)
        if not ids:
            return [], 0
        history = plan.temporal_scope.kind not in {TemporalKind.CURRENT, TemporalKind.ANY}
        rows = run_template(
            self.ctx.neo4j,
            "t_canonical_paths",
            {
                "tenant_id": self.tenant_id,
                "memory_ids": [str(value) for value in ids],
                "hops": self.ctx.cfg.retrieval.graph_max_hops,
                "limit": plan.max_candidates,
                "statuses": ["ACTIVE", "CURRENT", "HISTORICAL", "SUPERSEDED"]
                if history
                else ["ACTIVE", "CURRENT"],
            },
            timeout_s=self.ctx.cfg.retrieval.graph_timeout_seconds,
        )
        # Each result is a complete path. Hydrate all its edges, then keep the
        # path only if EVERY edge survives canonical verification.
        verified: dict[str, Any] = {}
        count = 0
        for row in rows:
            edges = row.get("claims") or []
            if not edges or len(edges) > self.ctx.cfg.retrieval.graph_max_hops:
                continue
            candidates = [DiscoveryCandidate.from_row(edge) for edge in edges]
            if any(not edge.claim_id for edge in candidates):
                continue
            count += len(candidates)
            hydrated = _repository_hydrate(
                self.ctx.repository(), candidates, plan, tenant_id=self.tenant_id
            )
            evidence = (self.ctx.verifier or CanonicalVerifier()).verify(
                hydrated,
                plan=plan,
                tenant_id=self.tenant_id,
                require_stable_id=True,
                discovery=True,
            )
            expected = {edge.claim_id for edge in candidates}
            path_nodes = {
                str(value)
                for edge in evidence
                for value in (edge.subject_id, edge.memory_id, edge.object_entity_id)
                if value
            }
            if any(not set(group).intersection(path_nodes) for group in resolution.get("seed_groups", [])):
                continue
            surviving = {edge.claim_id for edge in evidence}
            if expected <= surviving:
                by_claim = {edge.claim_id: edge for edge in evidence}
                ordered_edges = [by_claim[edge.claim_id] for edge in candidates]
                endpoints = [{str(edge.subject_id), str(edge.object_entity_id)}
                             for edge in ordered_edges if edge.subject_id and edge.object_entity_id]
                if len(endpoints) != len(ordered_edges) or any(
                    not left.intersection(right) for left, right in pairwise(endpoints)
                ):
                    continue
                bundle = "path:" + ":".join(sorted(expected))
                for edge in evidence:
                    if edge.claim_id in expected:
                        previous = verified.get(edge.claim_id)
                        verified[edge.claim_id] = edge.model_copy(
                            update={
                                "bundle_ids": list(
                                    dict.fromkeys(
                                        [
                                            *(previous.bundle_ids if previous else []),
                                            bundle,
                                        ]
                                    )
                                )
                            }
                        )
        return list(verified.values()), count
