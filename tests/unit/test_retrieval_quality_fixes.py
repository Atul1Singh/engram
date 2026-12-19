"""Unit tests for general retrieval quality, lexical search, and packing fixes."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

from engram.models.core import CompletionResult
from engram.models.frontier import FrontierVerdict
from engram.retrieval.domain import DiscoveryCandidate, RetrievalPlan, VerifiedEvidence
from engram.retrieval.orchestrator import (
    AmbiguousEntityReferenceError,
    _hydrate_typed_repository,
    run_query,
)
from engram.retrieval.planner import AdaptivePlanner
from engram.retrieval.sufficiency import (
    EvidenceItem,
    SufficiencyController,
    canonical_items,
    evidence_identity,
    evidence_payload,
    pack_items,
    render_items,
    requirements_for,
)
from engram.retrieval.tools import ConversationContext, MemoryTools, lexical_query
from tests.unit.test_adaptive_retrieval import DirectRepository, RecordingFrontier, _context


def test_planner_strips_sentence_starting_modals_from_entity_hints():
    plan_a = AdaptivePlanner().plan("Would Caroline still want to pursue counseling?")
    assert plan_a.entity_hints == ["Caroline"]
    plan_b = AdaptivePlanner().plan("Could Melanie and LGBTQ advocates attend?")
    assert "Melanie" in plan_b.entity_hints
    assert not any(h.startswith("Could ") for h in plan_b.entity_hints)
    plan_c = AdaptivePlanner().plan("Should Atul Singh lead the launch?")
    assert "Atul Singh" in plan_c.entity_hints


def test_lexical_query_strips_possessives_contraction_fragments_and_noise():
    assert lexical_query("What would Caroline's political leaning likely be?") == (
        "caroline | political | leaning"
    )
    assert lexical_query("When did Caroline and Melanie go to a pride festival together?") == (
        "caroline | melanie | pride | festival"
    )
    q = lexical_query("If she hadn't received support growing up, what would happen?")
    assert "hadn" not in q.split(" | ")
    assert "t" not in q.split(" | ")
    assert "received" in q and "support" in q and "growing" in q


def test_topical_summary_search_and_idf_ranking_avoid_name_and_year_flooding():
    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.cfg.retrieval.past_session_limit = 2

    summary_queries: list[str] = []
    ctx.memory_repository.search_session_summaries = lambda q, **_: (
        summary_queries.append(q) or [{"session_id": "s006"}]
    )

    records = [
        {
            "event_id": "e-noise-zero",
            "session_id": "s018",
            "score": 0.0,
            "payload": {"turn_pair": {"user": {"content": "[1 Oct, 2023] Melanie: Hi 2023!", "turn_idx": 0}}},
        },
        {
            "event_id": "e-year-only",
            "session_id": "s017",
            "score": 0.1,
            "payload": {"turn_pair": {"user": {"content": "[2 Oct, 2023] Melanie: Busy year.", "turn_idx": 0}}},
        },
        {
            "event_id": "e-beach-1",
            "session_id": "s006",
            "score": 0.4,
            "payload": {"turn_pair": {"user": {"content": "[6 July, 2023] Melanie: Camping at the beach!", "turn_idx": 0}}},
        },
        {
            "event_id": "e-beach-2",
            "session_id": "s010",
            "score": 0.4,
            "payload": {"turn_pair": {"user": {"content": "[20 July, 2023] Melanie: Went to the beach.", "turn_idx": 0}}},
        },
    ]
    ctx.control_plane = SimpleNamespace(search_session_events=Mock(return_value=records))
    plan = AdaptivePlanner().plan("How many times has Melanie gone to the beach in 2023?")
    result = MemoryTools(ctx, tenant_id="_default", session_id="s019").past_session_search(plan)

    assert summary_queries and "melanie" not in summary_queries[0]
    assert {s["event_id"] for s in result.sources} == {"e-beach-1", "e-beach-2"}


def test_topic_only_fallback_triggers_when_summary_hints_are_score_zero():
    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.cfg.retrieval.past_session_limit = 3
    ctx.memory_repository.search_session_summaries = lambda *a, **k: [{"session_id": "s016"}]

    seen_queries: list[tuple[str, list[str]]] = []

    def search(q, **kwargs):
        seen_queries.append((q, list(kwargs.get("session_ids") or [])))
        if "&" in q:
            return [
                {
                    "event_id": "s016-noise",
                    "session_id": "s016",
                    "score": 0.0,
                    "payload": {"turn_pair": {"user": {"content": "Melanie: hello", "turn_idx": 0}}},
                }
            ]
        return [
            {
                "event_id": "s016-art",
                "session_id": "s016",
                "score": 0.5,
                "payload": {"turn_pair": {"user": {"content": "Caroline: How long practicing art?", "turn_idx": 2}}},
            }
        ]

    ctx.control_plane = SimpleNamespace(search_session_events=search)
    plan = AdaptivePlanner().plan("How long has Melanie been practicing art?")
    result = MemoryTools(ctx, tenant_id="_default", session_id="s019").past_session_search(plan)

    assert len(seen_queries) == 2
    assert seen_queries[1][0] == "practicing | art"
    assert seen_queries[1][1] == []
    assert result.sources[0]["event_id"] == "s016-art"


def test_count_and_plural_example_questions_include_documented_items():
    count_reqs = requirements_for(
        RetrievalPlan(query="How many times has Melanie gone to the beach?", entity_hints=["Melanie"])
    )
    assert {r.id for r in count_reqs} == {"documented_items", "question"}
    assert not next(r for r in count_reqs if r.id == "documented_items").exhaustive
    assert next(r for r in count_reqs if r.id == "question").exhaustive

    plural_reqs = requirements_for(
        RetrievalPlan(query="What are some changes Caroline has faced?", entity_hints=["Caroline"])
    )
    assert {r.id for r in plural_reqs} == {"documented_items", "question"}


def test_l3_facts_ambiguity_continues_to_vector_and_preserves_partial_answer(monkeypatch):
    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.frontier.answer = Mock(
        return_value=FrontierVerdict("ANSWER", answer="2022")
    )

    vec_row = VerifiedEvidence(
        memory_id="ep-1",
        claim_id="c-1",
        tenant_id="_default",
        subject_name="Caroline",
        predicate="ATTENDED",
        object_value="Pride fest (2022)",
        retrieval_score=0.032,
        provenance=[{"source_span": {"role": "user", "quote": "We went to Pride fest last year (2022)."}}],
    )

    def complete(**kwargs):
        payload = json.loads(kwargs["user_prompt"])
        if "answer" in payload:
            return CompletionResult(
                output={"supported": True, "citations": [{"evidence_id": "canonical:c-1", "quote": "Pride fest last year (2022)"}]},
                raw_text="{}",
            )
        ev_ids = {item["id"] for item in payload["evidence"]}
        if "canonical:c-1" in ev_ids:
            return CompletionResult(
                output={
                    "requirements": [
                        {
                            "requirement_id": r["id"],
                            "status": "SUPPORTED",
                            "citations": [{"evidence_id": "canonical:c-1", "quote": "Pride fest last year (2022)"}],
                        }
                        for r in payload["requirements"]
                    ]
                },
                raw_text="{}",
            )
        return CompletionResult(
            output={"requirements": [{"requirement_id": r["id"], "status": "MISSING", "citations": []} for r in payload["requirements"]]},
            raw_text="{}",
        )

    ctx.core = SimpleNamespace(complete=complete)
    monkeypatch.setattr(MemoryTools, "current_session_search", lambda *_: ConversationContext())
    monkeypatch.setattr(MemoryTools, "past_session_search", lambda *_: ConversationContext())
    monkeypatch.setattr(
        MemoryTools,
        "facts_search",
        Mock(side_effect=AmbiguousEntityReferenceError("Caroline", ["id-1", "id-2"])),
    )
    monkeypatch.setattr(MemoryTools, "semantic_memory_search", lambda *_: ([vec_row], 1))
    monkeypatch.setattr(MemoryTools, "graph_search", lambda *_: ([], 0))

    result = run_query(ctx, session_id=None, query="When did Caroline go to a pride fesetival?")
    assert result.answer == "2022"
    assert result.answerability == "ANSWERABLE"
    assert "L3_VECTOR" in result.retrieval_metadata.levels_visited
    assert any(t["name"] == "facts_search" and t["status"] == "ambiguous" for t in result.retrieval_metadata.tool_calls)


def test_l3_facts_ambiguity_exhausts_honestly_when_vector_has_records_but_no_support(monkeypatch):
    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.core = SimpleNamespace(
        complete=lambda **kw: CompletionResult(
            output={
                "requirements": [
                    {"requirement_id": r["id"], "status": "MISSING", "citations": []}
                    for r in json.loads(kw["user_prompt"])["requirements"]
                ]
            },
            raw_text="{}",
        )
    )
    unrelated = VerifiedEvidence(
        memory_id="ep-2",
        claim_id="c-2",
        tenant_id="_default",
        subject_name="Caroline",
        predicate="OWNS",
        object_value="necklace",
        retrieval_score=0.02,
    )
    monkeypatch.setattr(MemoryTools, "current_session_search", lambda *_: ConversationContext())
    monkeypatch.setattr(MemoryTools, "past_session_search", lambda *_: ConversationContext())
    monkeypatch.setattr(
        MemoryTools,
        "facts_search",
        Mock(side_effect=AmbiguousEntityReferenceError("Melanie", ["id-1", "id-2"])),
    )
    monkeypatch.setattr(MemoryTools, "semantic_memory_search", lambda *_: ([unrelated], 1))
    monkeypatch.setattr(MemoryTools, "graph_search", lambda *_: ([], 0))

    result = run_query(ctx, session_id=None, query="What does Melanie's necklace symbolize?")
    assert result.answerability == "INSUFFICIENT_EVIDENCE"
    assert result.retrieval_metadata.stop_reason == "cascade-exhausted"


def test_pack_items_interleaves_semantic_scores_and_deduplicates_same_event_claims():
    row_a = VerifiedEvidence(
        memory_id="m1", claim_id="c1", tenant_id="t", subject_name="Caroline",
        predicate="OPPOSED", object_value="intolerance", retrieval_score=0.033,
        provenance=[{"source_event_id": "evt-1", "source_span": {"role": "user", "quote": "Ran into conservatives."}}],
    )
    row_dup = VerifiedEvidence(
        memory_id="m1", claim_id="c2", tenant_id="t", subject_name="Caroline",
        predicate="FELT", object_value="upset", retrieval_score=0.032,
        provenance=[{"source_event_id": "evt-1", "source_span": {"role": "user", "quote": "Ran into conservatives."}}],
    )
    row_b = VerifiedEvidence(
        memory_id="m2", claim_id="c3", tenant_id="t", subject_name="Caroline",
        predicate="SUPPORTS", object_value="equality", retrieval_score=0.030,
        provenance=[{"source_event_id": "evt-2", "source_span": {"role": "user", "quote": "Advocating for inclusivity."}}],
    )
    items = canonical_items([row_a, row_dup, row_b], "t")
    # retrieval_score must never affect evidence_identity or leak into LLM payload.
    assert evidence_identity(items[0]) == evidence_identity(items[0].model_copy(update={"retrieval_score": None}))
    assert all("retrieval_score" not in row for row in evidence_payload(items))

    from engram import tokens

    budget = tokens.count_tokens(render_items([items[0], items[2]])) + 4
    packed, _ = pack_items(items, "What is Caroline's political leaning?", budget)
    assert [item.id for item in packed] == ["canonical:c1", "canonical:c3"]


def test_valid_citations_accept_unescaped_quotes_from_json_source_list():
    item = canonical_items(
        [
            VerifiedEvidence(
                memory_id="m1",
                claim_id="c1",
                tenant_id="t",
                subject_name="Caroline",
                predicate="SAID",
                object_value="quote",
                provenance=[{"source_span": {"role": "user", "quote": 'She said "hello" to everyone.'}}],
            )
        ],
        "t",
    )[0]
    from engram.retrieval.sufficiency import Citation

    assert SufficiencyController._valid_citations(
        [Citation(evidence_id=item.id, quote='She said "hello"')], [item]
    )
    assert not SufficiencyController._valid_citations(
        [Citation(evidence_id=item.id, quote='She said "goodbye"')], [item]
    )


def test_hybrid_hydration_retains_claims_when_predicate_hint_matches_none():
    mem_id = "19c47c67-75bf-4a57-aa13-9f03d073f775"
    claim = SimpleNamespace(
        id=UUID("11111111-1111-1111-1111-111111111111"),
        subject_id=UUID(mem_id),
        predicate="PRACTICES",
        object_entity_id=None,
        object_value="painting and pottery",
        object_type="STRING",
        status="ACTIVE",
        confidence=0.95,
        valid_from=None,
        valid_until=None,
        asserted_at=None,
        conflict=False,
    )
    repo = SimpleNamespace(
        get_current_state=Mock(
            return_value=SimpleNamespace(
                node=SimpleNamespace(
                    tenant_id="t", memory_type="ENTITY", canonical_name="Melanie", revision=1, status="ACTIVE"
                ),
                current_version=None,
                claims=[claim],
                aliases=[],
            )
        ),
        get_evidence=Mock(return_value=[]),
    )
    plan = RetrievalPlan(query="How long practicing art?", predicate_hint="WENT_TO_BEACH")
    hybrid_candidate = DiscoveryCandidate(memory_id=mem_id, tenant_id="t", retrieval_level="L2_hybrid")
    rows = _hydrate_typed_repository(repo, [hybrid_candidate], plan, tenant_id="t")
    assert len(rows) == 1 and rows[0].predicate == "PRACTICES"


def test_l3_facts_ambiguity_preserves_l2_partial_answer_at_exhaustion(monkeypatch):
    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.frontier.answer = Mock(
        return_value=FrontierVerdict("ANSWER", answer="2 documented times (scope may not be complete)")
    )
    beach_turn = ConversationContext(
        text="Melanie: Went to the beach twice.",
        sources=[{"event_id": "e-1", "session_id": "s006"}],
        items=[
            EvidenceItem(
                id="event:e-1:user:0",
                text="Melanie: Went to the beach twice.",
                source_kind="conversation_record",
                tenant_id="_default",
                role="user",
                source={"event_id": "e-1", "session_id": "s006", "turn_idx": 0},
            )
        ],
    )

    def complete(**kwargs):
        payload = json.loads(kwargs["user_prompt"])
        if "answer" in payload:
            return CompletionResult(
                output={"supported": True, "citations": [{"evidence_id": "event:e-1:user:0", "quote": "beach twice"}]},
                raw_text="{}",
            )
        return CompletionResult(
            output={
                "requirements": [
                    {
                        "requirement_id": r["id"],
                        "status": "SUPPORTED" if r["id"] == "documented_items" else "UNKNOWN",
                        "citations": [{"evidence_id": "event:e-1:user:0", "quote": "beach twice"}] if r["id"] == "documented_items" else [],
                    }
                    for r in payload["requirements"]
                ]
            },
            raw_text="{}",
        )

    ctx.core = SimpleNamespace(complete=complete)
    monkeypatch.setattr(MemoryTools, "current_session_search", lambda *_: ConversationContext())
    monkeypatch.setattr(MemoryTools, "past_session_search", lambda *_: beach_turn)
    monkeypatch.setattr(
        MemoryTools,
        "facts_search",
        Mock(side_effect=AmbiguousEntityReferenceError("Melanie", ["id-1", "id-2"])),
    )
    monkeypatch.setattr(MemoryTools, "semantic_memory_search", lambda *_: ([], 0))
    monkeypatch.setattr(MemoryTools, "graph_search", lambda *_: ([], 0))

    result = run_query(ctx, session_id=None, query="How many times has Melanie gone to the beach?")
    assert result.answerability == "PARTIALLY_ANSWERABLE"
    assert result.retrieval_metadata.stop_reason == "supported-at-exhaustion"
    assert "2" in result.answer


def test_l3_facts_ambiguity_still_reports_ambiguous_when_deeper_stages_empty(monkeypatch):
    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    monkeypatch.setattr(MemoryTools, "current_session_search", lambda *_: ConversationContext())
    monkeypatch.setattr(MemoryTools, "past_session_search", lambda *_: ConversationContext())
    monkeypatch.setattr(
        MemoryTools,
        "facts_search",
        Mock(side_effect=AmbiguousEntityReferenceError("Alex", ["id-1", "id-2"])),
    )
    monkeypatch.setattr(MemoryTools, "semantic_memory_search", lambda *_: ([], 0))
    monkeypatch.setattr(MemoryTools, "graph_search", lambda *_: ([], 0))

    result = run_query(ctx, session_id=None, query="What is Alex's current role?")
    assert result.answerability == "INSUFFICIENT_EVIDENCE"
    assert result.retrieval_metadata.stop_reason == "ambiguous-entity-reference"


def test_enforce_l1_defers_semantic_answer_to_l2_unless_anchored_or_capped(monkeypatch):
    l1_item = EvidenceItem(
        id="session:s019:user:0",
        text="Caroline: Passed the adoption interview!",
        source_kind="conversation_record",
        tenant_id="_default",
        role="user",
        source={"session_id": "s019", "turn_idx": 0},
    )
    l2_item = EvidenceItem(
        id="event:e-2:user:0",
        text="Caroline: Thrilled to make a family for kids who need one.",
        source_kind="conversation_record",
        tenant_id="_default",
        role="user",
        source={"event_id": "e-2", "session_id": "s002", "turn_idx": 0},
    )

    def make_ctx():
        ctx = _context(None, RecordingFrontier())
        ctx.cfg.retrieval.quality_mode = "enforce"
        ctx.control_plane = SimpleNamespace(search_session_events=Mock(return_value=[]))
        ctx.frontier.answer = Mock(return_value=FrontierVerdict("ANSWER", answer="creating a family"))
        ctx.core = SimpleNamespace(
            complete=lambda **kw: CompletionResult(
                output=(
                    {"supported": True, "citations": [{"evidence_id": l1_item.id, "quote": "adoption interview"}]}
                    if "answer" in json.loads(kw["user_prompt"])
                    else {
                        "requirements": [
                            {
                                "requirement_id": r["id"],
                                "status": "SUPPORTED",
                                "citations": [{"evidence_id": l1_item.id, "quote": "adoption interview"}],
                            }
                            for r in json.loads(kw["user_prompt"])["requirements"]
                        ]
                    }
                ),
                raw_text="{}",
            )
        )
        return ctx

    monkeypatch.setattr(MemoryTools, "current_session_search", lambda *_: ConversationContext(text=l1_item.text, items=[l1_item], sources=[l1_item.source]))
    monkeypatch.setattr(MemoryTools, "current_session_originals", lambda *_: ConversationContext())
    monkeypatch.setattr(MemoryTools, "past_session_search", lambda *_: ConversationContext(text=l2_item.text, items=[l2_item], sources=[l2_item.source]))

    r_unanchored = run_query(make_ctx(), session_id="s019", query="What is Caroline excited about in adoption?")
    assert "L2" in r_unanchored.retrieval_metadata.levels_visited
    assert r_unanchored.retrieval_metadata.stop_reason == "sufficient-at-L2"

    r_anchored = run_query(make_ctx(), session_id="s019", query="What did Caroline just say about adoption?")
    assert r_anchored.retrieval_metadata.levels_visited == ["L0", "L1"]
    assert r_anchored.retrieval_metadata.stop_reason == "sufficient-at-L1"

    r_capped = run_query(make_ctx(), session_id="s019", query="What is Caroline excited about in adoption?", max_depth="L1")
    assert r_capped.retrieval_metadata.levels_visited == ["L0", "L1"]


def test_valid_citations_accept_whitespace_collapsed_multiline_quotes():
    from engram.retrieval.sufficiency import Citation

    item = EvidenceItem(
        id="canonical:c1",
        text="subject: Caroline\npredicate: CONSIDERING_CAREER_IN\nobject_value: counseling",
        source_kind="canonical",
        tenant_id="t",
    )
    assert SufficiencyController._valid_citations(
        [Citation(evidence_id="canonical:c1", quote="subject: Caroline predicate: CONSIDERING_CAREER_IN object_value: counseling")],
        [item],
    )
    assert not SufficiencyController._valid_citations(
        [Citation(evidence_id="canonical:c1", quote="subject: Caroline predicate: INVENTED")],
        [item],
    )


def test_terminal_partial_disables_need_more_and_ensures_scope_qualification():
    from engram.retrieval.orchestrator import RetrievalMetadata
    from engram.retrieval.sufficiency import Citation, RequirementSupport, SufficiencyDecision
    from engram.retrieval.sufficiency import Citation, RequirementSupport, SufficiencyDecision

    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.frontier.answer = Mock(return_value=FrontierVerdict("ANSWER", answer="2"))
    ctx.core = SimpleNamespace(
        complete=lambda **kw: CompletionResult(
            output={"supported": True, "citations": [{"evidence_id": "e1", "quote": "beach twice"}]},
            raw_text="{}",
        )
    )
    plan = RetrievalPlan(query="How many times did Melanie go to the beach?")
    ctrl = SufficiencyController(ctx, RetrievalMetadata(), plan, "_default")
    ctrl.items = [
        EvidenceItem(id="e1", text="Melanie went to the beach twice.", source_kind="conversation_record", tenant_id="_default", role="user")
    ]
    dec = SufficiencyDecision(
        state="PARTIALLY_ANSWERABLE",
        requirements=[RequirementSupport(requirement_id="documented_items", status="SUPPORTED")],
        basis="semantic",
        fingerprint="fp-1",
        reason="documented",
    )
    answer = ctrl.answer(dec, terminal=True)
    assert ctx.frontier.answer.call_args.kwargs["allow_need_more"] is False
    assert answer.startswith("2")
    assert "documented records" in answer


def test_valid_citations_resolve_unique_event_prefix_only_when_unambiguous():
    from engram.retrieval.sufficiency import Citation

    item = EvidenceItem(
        id="event:evt-123:user:28",
        text="We had a blast last year at the Pride fest.",
        source_kind="conversation_record",
        tenant_id="t",
        role="user",
    )
    cit = Citation(evidence_id="event:evt-123", quote="blast last year at the Pride fest")
    assert SufficiencyController._valid_citations([cit], [item])
    assert cit.evidence_id == "event:evt-123:user:28"

    # Must reject if two turns share the prefix and both contain the quote.
    dup = item.model_copy(update={"id": "event:evt-123:user:30"})
    amb = Citation(evidence_id="event:evt-123", quote="blast last year")
    assert not SufficiencyController._valid_citations([amb], [item, dup])

    # Must reject invented prefix even when quote matches.
    bad = Citation(evidence_id="event:evt-999", quote="blast last year")
    assert not SufficiencyController._valid_citations([bad], [item])


def test_assess_retains_verified_citations_when_one_extra_citation_has_ellipsis():
    from engram.retrieval.orchestrator import RetrievalMetadata
    from engram.retrieval.sufficiency import Citation, RequirementSupport, SufficiencyDecision

    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    item = EvidenceItem(
        id="event:e1:user:0",
        text="Melanie: Glad you have support! Camping at the beach was fun.",
        source_kind="conversation_record",
        tenant_id="_default",
        role="user",
    )
    plan = RetrievalPlan(query="How many times did Melanie go to the beach?")
    ctrl = SufficiencyController(ctx, RetrievalMetadata(), plan, "_default")
    ctx.core = SimpleNamespace(
        complete=lambda **kw: CompletionResult(
            output={
                "requirements": [
                    {
                        "requirement_id": "documented_items",
                        "status": "SUPPORTED",
                        "citations": [
                            {"evidence_id": "event:e1:user:0", "quote": "Melanie: ... Camping at the beach"},
                            {"evidence_id": "event:e1:user:0", "quote": "Camping at the beach was fun."},
                        ],
                    },
                    {"requirement_id": "question", "status": "MISSING", "citations": []},
                ]
            },
            raw_text="{}",
        )
    )
    decision = ctrl.assess([item], "L2")
    assert decision.state == "PARTIALLY_ANSWERABLE"
    doc_req = next(r for r in decision.requirements if r.requirement_id == "documented_items")
    assert [c.quote for c in doc_req.citations] == ["Camping at the beach was fun."]


def test_extract_relative_anchors_computes_exact_dates_and_years():
    from engram.retrieval.sufficiency import _extract_relative_anchors

    items = [
        EvidenceItem(
            id="canonical:1",
            text="predicate: STARTED_ON\nobject_value: art seven years before 2023-09-13",
            source_kind="canonical",
            tenant_id="t",
        ),
        EvidenceItem(
            id="e2",
            text="[12:09 am on 13 September, 2023] Melanie: Seven years now!",
            source_kind="conversation_record",
            tenant_id="t",
            timestamp="2023-09-13T00:09:00+00:00",
        ),
        EvidenceItem(
            id="e3",
            text="[1:50 pm on 17 August, 2023] Caroline: We went last year.",
            source_kind="conversation_record",
            tenant_id="t",
        ),
        EvidenceItem(
            id="e4",
            text="[8:18 pm on 6 July, 2023] Melanie: Went yesterday.",
            source_kind="conversation_record",
            tenant_id="t",
        ),
        EvidenceItem(
            id="e5",
            text="[8:56 pm on 20 July, 2023] Caroline: Joined last Tues and met last week.",
            source_kind="conversation_record",
            tenant_id="t",
        ),
    ]
    joined = "\n".join(_extract_relative_anchors(items))
    assert "Since 2016" in joined
    assert "-> 2022" in joined
    assert "-> 5 July 2023" in joined
    assert "The Tuesday before 20 July 2023" in joined
    assert "The week before 20 July 2023" in joined


def test_prepare_skips_duplicate_full_question_clause():
    from engram.retrieval.orchestrator import RetrievalMetadata
    from engram.retrieval.sufficiency import Citation, RequirementSupport, SufficiencyDecision

    q = "When did Alice and Bob go to the festival?"
    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.core = SimpleNamespace(
        complete=lambda **kw: CompletionResult(output={"question_spans": [q]}, raw_text="{}")
    )
    ctrl = SufficiencyController(ctx, RetrievalMetadata(), RetrievalPlan(query=q), "_default")
    ctrl.prepare()
    assert [r.id for r in ctrl.requirements] == ["question"]


def test_output_support_retries_citation_format_once_without_repeating_generation():
    from engram.retrieval.orchestrator import RetrievalMetadata
    from engram.retrieval.sufficiency import Citation, RequirementSupport, SufficiencyDecision
    from engram.retrieval.sufficiency import Citation, RequirementSupport, SufficiencyDecision

    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.frontier.answer = Mock(return_value=FrontierVerdict("ANSWER", answer="Since 2016"))
    calls = {"n": 0}

    def complete(**kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return CompletionResult(
                output={"supported": True, "citations": [{"evidence_id": "e1", "quote": "Seven ... now"}]},
                raw_text="{}",
            )
        return CompletionResult(
            output={"supported": True, "citations": [{"evidence_id": "e1", "quote": "Seven years now"}]},
            raw_text="{}",
        )

    ctx.core = SimpleNamespace(complete=complete)
    ctrl = SufficiencyController(
        ctx, RetrievalMetadata(), RetrievalPlan(query="How long has Melanie practiced art?"), "_default"
    )
    ctrl.items = [
        EvidenceItem(
            id="e1",
            text="[12:09 am on 13 September, 2023] Melanie: Seven years now!",
            source_kind="conversation_record",
            tenant_id="_default",
            role="user",
        )
    ]
    dec = SufficiencyDecision(
        state="ANSWERABLE",
        requirements=[RequirementSupport(requirement_id="question", status="SUPPORTED")],
        basis="semantic",
        fingerprint="fp-repair",
        reason="ok",
    )
    assert ctrl.answer(dec) == "Since 2016"
    assert calls["n"] == 2
    assert ctx.frontier.answer.call_count == 1
    assert ctrl.md.declared_support == [{"evidence_id": "e1", "quote": "Seven years now"}]


def test_quality_cascade_preserves_best_partial_when_later_stage_is_unknown(monkeypatch):
    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.frontier.answer = Mock(return_value=FrontierVerdict("ANSWER", answer="2"))
    l2_item = EvidenceItem(
        id="event:e1:user:0",
        text="Melanie: Went to the beach twice.",
        source_kind="conversation_record",
        tenant_id="_default",
        role="user",
        source={"event_id": "e1", "session_id": "s006", "turn_idx": 0},
    )
    l2_ctx = ConversationContext(text=l2_item.text, items=[l2_item], sources=[{"event_id": "e1"}])
    vec_row = VerifiedEvidence(
        memory_id="m1", claim_id="c1", tenant_id="_default", subject_name="Melanie", predicate="NOTE", object_value="unrelated"
    )

    def complete(**kw):
        payload = json.loads(kw["user_prompt"])
        if "answer" in payload:
            return CompletionResult(
                output={"supported": True, "citations": [{"evidence_id": "event:e1:user:0", "quote": "beach twice"}]},
                raw_text="{}",
            )
        has_canonical = any(e["id"].startswith("canonical:") for e in payload["evidence"])
        if not has_canonical:
            return CompletionResult(
                output={
                    "requirements": [
                        {
                            "requirement_id": r["id"],
                            "status": "SUPPORTED" if r["id"] == "documented_items" else "MISSING",
                            "citations": [{"evidence_id": "event:e1:user:0", "quote": "beach twice"}] if r["id"] == "documented_items" else [],
                        }
                        for r in payload["requirements"]
                    ]
                },
                raw_text="{}",
            )
        return CompletionResult(
            output={
                "requirements": [
                    {"requirement_id": r["id"], "status": "UNKNOWN", "citations": []}
                    for r in payload["requirements"]
                ]
            },
            raw_text="{}",
        )

    ctx.core = SimpleNamespace(complete=complete)
    monkeypatch.setattr(MemoryTools, "current_session_search", lambda *_: ConversationContext())
    monkeypatch.setattr(MemoryTools, "past_session_search", lambda *_: l2_ctx)
    monkeypatch.setattr(MemoryTools, "facts_search", lambda *_: ([], 0))
    monkeypatch.setattr(MemoryTools, "semantic_memory_search", lambda *_: ([vec_row], 1))
    monkeypatch.setattr(MemoryTools, "graph_search", lambda *_: ([], 0))

    result = run_query(ctx, session_id=None, query="How many times has Melanie gone to the beach?")
    assert result.answerability == "PARTIALLY_ANSWERABLE"
    assert result.retrieval_metadata.stop_reason == "supported-at-exhaustion"
    assert result.answer.startswith("2, ")


def test_search_terms_expand_broad_queries_and_round_robin_sessions():
    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.cfg.retrieval.past_session_limit = 3
    ctx.memory_repository.search_session_summaries = lambda *a, **k: []

    seen = []

    def search(q, **kwargs):
        seen.append(q)
        if "cycling" in q:
            return [
                {
                    "event_id": "e-s001",
                    "session_id": "s001",
                    "score": 0.3,
                    "payload": {"turn_pair": {"user": {"content": "Melanie: I love cycling.", "turn_idx": 0}}},
                },
                {
                    "event_id": "e-s009",
                    "session_id": "s009",
                    "score": 0.3,
                    "payload": {"turn_pair": {"user": {"content": "Melanie: Enjoy gardening.", "turn_idx": 0}}},
                },
            ]
        return [
            {
                "event_id": f"e-s005-{i}",
                "session_id": "s005",
                "score": 0.5,
                "payload": {"turn_pair": {"user": {"content": f"Melanie: activity {i}", "turn_idx": i}}},
            }
            for i in range(4)
        ]

    ctx.control_plane = SimpleNamespace(search_session_events=search)
    plan = RetrievalPlan(
        query="What activities does Melanie partake in?",
        entity_hints=["Melanie"],
        search_terms=["cycling", "gardening"],
    )
    result = MemoryTools(ctx, tenant_id="_default", session_id="s019").past_session_search(plan)
    assert len(seen) == 2 and "cycling" in seen[1] and "gardening" in seen[1]
    assert {s["session_id"] for s in result.sources} == {"s005", "s001", "s009"}


def test_retrieval_tool_arguments_truncates_and_deduplicates_search_terms():
    from engram.retrieval.frontier_tools import RetrievalToolArguments

    raw = [f" term-{i} " for i in range(20)] + ["TERM-0", "", "   "]
    args = RetrievalToolArguments.model_validate({"search_terms": raw})
    assert len(args.search_terms) == 16
    assert args.search_terms[0] == "term-0"
    assert args.search_terms[-1] == "term-15"


def test_extract_count_groups_merges_same_session_citations():
    from engram.retrieval.sufficiency import (
        Citation,
        RequirementSupport,
        SufficiencyDecision,
        _extract_count_groups,
    )

    items = [
        EvidenceItem(
            id="event:e1:user:30",
            text="[8:18 pm on 6 July, 2023] Melanie: Camping at the beach.",
            source_kind="conversation_record",
            tenant_id="t",
            source={"session_id": "s006"},
        ),
        EvidenceItem(
            id="event:e2:user:14",
            text="[8:56 pm on 20 July, 2023] Melanie: Went to the beach recently.",
            source_kind="conversation_record",
            tenant_id="t",
            source={"session_id": "s010"},
        ),
        EvidenceItem(
            id="event:e3:user:18",
            text="[8:56 pm on 20 July, 2023] Melanie: Kids happy at the beach!",
            source_kind="conversation_record",
            tenant_id="t",
            source={"session_id": "s010"},
        ),
    ]
    dec = SufficiencyDecision(
        state="PARTIALLY_ANSWERABLE",
        requirements=[
            RequirementSupport(
                requirement_id="documented_items",
                status="SUPPORTED",
                citations=[
                    Citation(evidence_id="event:e1:user:30", quote="beach"),
                    Citation(evidence_id="event:e2:user:14", quote="beach"),
                    Citation(evidence_id="event:e3:user:18", quote="beach"),
                    Citation(evidence_id="event:e3:user:18", quote="happy"),
                ],
            )
        ],
        basis="semantic",
        fingerprint="fp-count",
        reason="documented",
    )
    groups = _extract_count_groups(dec, items)
    assert groups["distinct_sessions"] == 2
    assert groups["total_cited_messages"] == 3
    by_sid = {g["session_id"]: g for g in groups["groups"]}
    assert by_sid["s006"]["message_count"] == 1 and by_sid["s006"]["date"] == "6 July 2023"
    assert by_sid["s010"]["message_count"] == 2 and by_sid["s010"]["date"] == "20 July 2023"


def test_terminal_answer_retries_once_when_output_support_rejects_overbroad_draft():
    from engram.retrieval.orchestrator import RetrievalMetadata
    from engram.retrieval.sufficiency import Citation, RequirementSupport, SufficiencyDecision
    from engram.retrieval.sufficiency import Citation, RequirementSupport, SufficiencyDecision

    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.frontier.answer = Mock(
        side_effect=[
            FrontierVerdict("ANSWER", answer="changing body, unrelated glass art"),
            FrontierVerdict("ANSWER", answer="changing body, losing unsupportive friends"),
        ]
    )

    def complete(**kw):
        payload = json.loads(kw["user_prompt"])
        if "unrelated" in payload["answer"]:
            return CompletionResult(output={"supported": False, "citations": []}, raw_text="{}")
        return CompletionResult(
            output={"supported": True, "citations": [{"evidence_id": "e1", "quote": "changing body"}]},
            raw_text="{}",
        )

    ctx.core = SimpleNamespace(complete=complete)
    ctrl = SufficiencyController(
        ctx,
        RetrievalMetadata(),
        RetrievalPlan(query="What are some changes Caroline has faced?"),
        "_default",
    )
    ctrl.items = [
        EvidenceItem(
            id="e1",
            text="Caroline: My changing body and a few friends couldn't handle it.",
            source_kind="conversation_record",
            tenant_id="_default",
            role="user",
        )
    ]
    dec = SufficiencyDecision(
        state="PARTIALLY_ANSWERABLE",
        requirements=[RequirementSupport(requirement_id="documented_items", status="SUPPORTED")],
        basis="semantic",
        fingerprint="fp-retry",
        reason="documented",
    )
    answer = ctrl.answer(dec, terminal=True)
    assert answer is not None and "changing body" in answer and "documented records" in answer
    assert ctx.frontier.answer.call_count == 2


def test_primary_hits_protected_from_expanded_eviction_and_typo_triggers_expansion():
    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.cfg.retrieval.past_session_limit = 2
    ctx.memory_repository.search_session_summaries = lambda *a, **k: []

    seen = []

    def search(q, **kwargs):
        seen.append(q)
        if "festival" in q:
            return [
                {
                    "event_id": "e-exp",
                    "session_id": "s012",
                    "score": 0.9,
                    "payload": {"turn_pair": {"user": {"content": "Caroline: festival parade march celebration.", "turn_idx": 1}}},
                }
            ]
        return [
            {
                "event_id": f"e-pri-{i}",
                "session_id": f"s00{i}",
                "score": 0.4,
                "payload": {"turn_pair": {"user": {"content": f"Caroline: pride event {i}.", "turn_idx": 0}}},
            }
            for i in range(4)
        ]

    ctx.control_plane = SimpleNamespace(search_session_events=search)
    plan = RetrievalPlan(
        query="When did Caroline go to a pride fesetival?",
        entity_hints=["Caroline"],
        search_terms=["festival", "parade", "march", "celebration"],
    )
    result = MemoryTools(ctx, tenant_id="_default", session_id="s019").past_session_search(plan)
    # Typo 'fesetival' has 0 hits in primary, so expansion still triggers despite lexical_count >= 4.
    assert len(seen) == 2 and "festival" in seen[1]
    # Primary hits remain protected ahead of expanded-only rows on narrow queries.
    assert all(s["event_id"].startswith("e-pri-") for s in result.sources)


def test_is_broad_enumeration_matches_plurals_and_kinds_not_singulars():
    for q in (
        "What kinds of books does Sam read?",
        "What types of music does Sam enjoy?",
        "What places has Sam visited?",
        "What fields would Sam study?",
        "What are some changes Sam faced?",
        "What activities does Sam partake in?",
    ):
        assert MemoryTools.is_broad_enumeration(q) is True, q
        assert any(r.operation == "documented_items" for r in requirements_for(RetrievalPlan(query=q))), q
    for q in (
        "What is Sam's job?",
        "What does Sam like?",
        "What news did Sam share?",
        "What class did Sam take?",
        "What process is Sam excited about?",
        "What business does Sam run?",
    ):
        assert MemoryTools.is_broad_enumeration(q) is False, q


def test_extract_relative_anchors_covers_calendar_phrases():
    from engram.retrieval.sufficiency import _extract_relative_anchors

    items = [
        EvidenceItem(
            id="e1",
            text=(
                "[10:00 am on 5 January, 2023] Sam: I started last month, moved 3 years ago, "
                "and have practiced for five years now. Went hiking yesterday, leaving tomorrow, "
                "met a couple of days ago, saw a show last weekend, and camped two weekends ago."
            ),
            source_kind="conversation_record",
            tenant_id="_default",
            role="user",
        )
    ]
    notes = " || ".join(_extract_relative_anchors(items, limit=20))
    assert "December 2022" in notes
    assert "2023 - 3 = 2020" in notes and "Since 2020" not in notes
    assert "Since 2018" in notes
    assert "4 January 2023" in notes
    assert "6 January 2023" in notes
    assert "3 January 2023" in notes
    assert "The weekend before 5 January 2023" in notes
    assert "2 weekends before 5 January 2023" in notes


def test_non_terminal_need_more_still_allows_terminal_answer_without_need_more():
    from engram.retrieval.orchestrator import RetrievalMetadata
    from engram.retrieval.sufficiency import Citation, RequirementSupport, SufficiencyDecision

    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.frontier.answer = Mock(
        side_effect=[
            FrontierVerdict("NEED_MORE", reason="want more"),
            FrontierVerdict("ANSWER", answer="Likely no"),
        ]
    )
    ctx.core = SimpleNamespace(
        complete=lambda **kw: CompletionResult(
            output={"supported": True, "citations": [{"evidence_id": "e1", "quote": "proud of you"}]},
            raw_text="{}",
        )
    )
    ctrl = SufficiencyController(
        ctx,
        RetrievalMetadata(),
        RetrievalPlan(query="Would Melanie be considered a member?"),
        "_default",
    )
    ctrl.items = [
        EvidenceItem(
            id="e1",
            text="Melanie: I am proud of you for spreading awareness.",
            source_kind="conversation_record",
            tenant_id="_default",
            role="user",
        )
    ]
    dec = SufficiencyDecision(
        state="ANSWERABLE",
        requirements=[RequirementSupport(requirement_id="question", status="SUPPORTED")],
        basis="semantic",
        fingerprint="fp-nm",
        reason="supported",
    )
    assert ctrl.answer(dec, terminal=False) is None
    assert ctrl.answer(dec, terminal=False) is None  # same non-terminal fp skipped
    assert ctx.frontier.answer.call_count == 1
    assert ctrl.answer(dec, terminal=True) == "Likely no"
    assert ctx.frontier.answer.call_count == 2
    assert ctx.frontier.answer.call_args.kwargs["allow_need_more"] is False


def test_high_temperature_exhaustion_recheck_recovers_missed_support_with_output_gate(monkeypatch):
    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.cfg.core_model.temperature = 1.0
    ctx.frontier.answer = Mock(return_value=FrontierVerdict("ANSWER", answer="2022"))
    ctx.frontier.plan = Mock(return_value=None)
    ctx.control_plane = SimpleNamespace(search_session_events=lambda *a, **k: [])
    l2_item = EvidenceItem(
        id="e-pride",
        text="[1:50 pm on 17 August, 2023] Caroline: We had a blast last year at the Pride fest.",
        source_kind="conversation_record",
        tenant_id="_default",
        role="user",
        source={"event_id": "evt-p", "session_id": "s012", "turn_idx": 0},
    )
    l2_ctx = ConversationContext(text=l2_item.text, items=[l2_item], sources=[{"event_id": "evt-p"}])
    suff_calls = {"n": 0}

    def complete(**kw):
        payload = json.loads(kw["user_prompt"])
        if "answer" in payload:
            return CompletionResult(
                output={"supported": True, "citations": [{"evidence_id": "e-pride", "quote": "last year at the Pride fest"}]},
                raw_text="{}",
            )
        if "question_spans" in kw.get("schema", "").lower() or "decompose" in kw.get("system_prompt", "").lower():
            return CompletionResult(output={"question_spans": [payload["question"]]}, raw_text="{}")
        suff_calls["n"] += 1
        # First sufficiency call misses; exhaustion recheck catches it and receives date_math_notes.
        if suff_calls["n"] == 1:
            assert any("2022" in note for note in payload.get("date_math_notes", []))
            return CompletionResult(
                output={"requirements": [{"requirement_id": "question", "status": "MISSING", "citations": []}]},
                raw_text="{}",
            )
        return CompletionResult(
            output={
                "requirements": [
                    {
                        "requirement_id": "question",
                        "status": "SUPPORTED",
                        "citations": [{"evidence_id": "e-pride", "quote": "last year at the Pride fest"}],
                    }
                ]
            },
            raw_text="{}",
        )

    ctx.core = SimpleNamespace(complete=complete)
    monkeypatch.setattr(MemoryTools, "current_session_search", lambda *_: ConversationContext())
    monkeypatch.setattr(MemoryTools, "past_session_search", lambda *_: l2_ctx)
    monkeypatch.setattr(MemoryTools, "facts_search", lambda *_: ([], 0))
    monkeypatch.setattr(MemoryTools, "semantic_memory_search", lambda *_: ([], 0))
    monkeypatch.setattr(MemoryTools, "graph_search", lambda *_: ([], 0))
    result = run_query(ctx, session_id=None, query="When did Caroline go to a pride festival?")
    assert result.answer == "2022"
    assert suff_calls["n"] >= 2


def test_citation_accepts_and_clips_long_verbatim_quotes():
    from engram.retrieval.sufficiency import Citation

    q651 = "x" * 651
    assert len(Citation(evidence_id="e1", quote=q651).quote) == 651
    q2500 = "y" * 2500
    assert len(Citation(evidence_id="e1", quote=q2500).quote) == 2000


def test_is_broad_enumeration_excludes_inferential_likely_queries():
    assert MemoryTools.is_broad_enumeration("What fields would Caroline be likely to pursue?") is False
    assert MemoryTools.is_broad_enumeration("What fields has Caroline studied?") is True


def test_count_groups_only_attached_for_event_counts_not_entity_counts():
    from engram.retrieval.orchestrator import RetrievalMetadata
    from engram.retrieval.sufficiency import Citation, RequirementSupport, SufficiencyDecision

    seen_msc = []
    for query in ("How many times has Melanie gone to the beach?", "How many children does Melanie have?"):
        ctx = _context(DirectRepository(), RecordingFrontier())
        ctx.cfg.retrieval.quality_mode = "enforce"
        ctx.frontier.answer = Mock(return_value=FrontierVerdict("ANSWER", answer="2"))
        ctx.core = SimpleNamespace(
            complete=lambda **kw: CompletionResult(
                output={"supported": True, "citations": [{"evidence_id": "e1", "quote": "Melanie"}]},
                raw_text="{}",
            )
        )
        ctrl = SufficiencyController(ctx, RetrievalMetadata(), RetrievalPlan(query=query), "_default")
        ctrl.items = [
            EvidenceItem(
                id="e1",
                text="Melanie: text",
                source_kind="conversation_record",
                tenant_id="_default",
                role="user",
                source={"session_id": "s1"},
            )
        ]
        dec = SufficiencyDecision(
            state="PARTIALLY_ANSWERABLE",
            requirements=[
                RequirementSupport(
                    requirement_id="documented_items",
                    status="SUPPORTED",
                    citations=[Citation(evidence_id="e1", quote="Melanie")],
                )
            ],
            basis="semantic",
            fingerprint="fp-cnt",
            reason="ok",
        )
        ctrl.answer(dec, terminal=True)
        seen_msc.append(ctx.frontier.answer.call_args.kwargs["msc"])
    assert "cited_event_groups" in seen_msc[0]
    assert "cited_event_groups" not in seen_msc[1]


def test_terminal_answer_retries_once_after_non_terminal_rejection():
    from engram.retrieval.orchestrator import RetrievalMetadata
    from engram.retrieval.sufficiency import Citation, RequirementSupport, SufficiencyDecision

    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.frontier.answer = Mock(
        side_effect=[
            FrontierVerdict("ANSWER", answer="Likely no because bad"),
            FrontierVerdict("ANSWER", answer="Likely no"),
        ]
    )

    def complete(**kw):
        payload = json.loads(kw["user_prompt"])
        if "because" in payload["answer"]:
            return CompletionResult(output={"supported": False, "citations": []}, raw_text="{}")
        return CompletionResult(
            output={"supported": True, "citations": [{"evidence_id": "e1", "quote": "scared"}]},
            raw_text="{}",
        )

    ctx.core = SimpleNamespace(complete=complete)
    ctrl = SufficiencyController(
        ctx,
        RetrievalMetadata(),
        RetrievalPlan(query="Would Melanie go on another roadtrip soon?"),
        "_default",
    )
    ctrl.items = [
        EvidenceItem(
            id="e1",
            text="Melanie: I was really scared during the accident.",
            source_kind="conversation_record",
            tenant_id="_default",
            role="user",
        )
    ]
    dec = SufficiencyDecision(
        state="ANSWERABLE",
        requirements=[RequirementSupport(requirement_id="question", status="SUPPORTED")],
        basis="semantic",
        fingerprint="fp-rej",
        reason="supported",
    )
    assert ctrl.answer(dec, terminal=False) is None
    assert ctrl.answer(dec, terminal=False) is None  # no repeat non-terminal
    assert ctx.frontier.answer.call_count == 1
    assert ctrl.answer(dec, terminal=True) == "Likely no"
    assert ctx.frontier.answer.call_count == 2
    assert ctrl.answer(dec, terminal=True) is None  # capped at 2 generations


def test_unmatched_topical_reserves_expanded_slots_beyond_primary_quota():
    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.cfg.retrieval.past_session_limit = 6
    ctx.memory_repository.search_session_summaries = lambda *a, **k: []

    def search(q, **kwargs):
        if "jobs" in q:
            return [
                {
                    "event_id": "e-exp-job",
                    "session_id": "s007",
                    "score": 0.8,
                    "payload": {"turn_pair": {"user": {"content": "Caroline: looking into counseling jobs.", "turn_idx": 5}}},
                }
            ]
        return [
            {
                "event_id": f"e-pri-{i}",
                "session_id": f"s00{i}",
                "score": 0.5,
                "payload": {"turn_pair": {"user": {"content": f"Caroline: career option {i}.", "turn_idx": 0}}},
            }
            for i in range(6)
        ]

    ctx.control_plane = SimpleNamespace(search_session_events=search)
    plan = RetrievalPlan(
        query="Would Caroline pursue writing as a career option?",
        entity_hints=["Caroline"],
        search_terms=["jobs", "counseling"],
    )
    result = MemoryTools(ctx, tenant_id="_default", session_id="s019").past_session_search(plan)
    ids = {s["event_id"] for s in result.sources}
    assert "e-exp-job" in ids
    assert sum(1 for eid in ids if eid.startswith("e-pri-")) == 5 or sum(1 for eid in ids if eid.startswith("e-pri-")) == 4


def test_retrieval_tool_arguments_normalizes_entity_hints_and_required_predicates():
    import pytest
    from pydantic import ValidationError
    from engram.retrieval.frontier_tools import RetrievalToolArguments

    args = RetrievalToolArguments.model_validate(
        {
            "entity_hints": [f"Person {i}" for i in range(20)],
            "required_predicates": [f"PRED_{i}" for i in range(20)],
        }
    )
    assert len(args.entity_hints) == 16 and len(args.required_predicates) == 16
    with pytest.raises(ValidationError):
        RetrievalToolArguments.model_validate({"unknown_extra_field": []})


def test_answer_orders_cited_evidence_first_and_passes_rejection_reason_to_retry():
    from engram.retrieval.orchestrator import RetrievalMetadata
    from engram.retrieval.sufficiency import Citation, RequirementSupport, SufficiencyDecision

    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.frontier.answer = Mock(
        side_effect=[
            FrontierVerdict("ANSWER", answer="support group, pride parade, concert"),
            FrontierVerdict("ANSWER", answer="support group, pride parade"),
        ]
    )

    def complete(**kw):
        payload = json.loads(kw["user_prompt"])
        if "concert" in payload["answer"]:
            return CompletionResult(
                output={
                    "supported": False,
                    "citations": [],
                    "reason": "'concert' is not an LGBTQ+ event",
                },
                raw_text="{}",
            )
        return CompletionResult(
            output={
                "supported": True,
                "citations": [{"evidence_id": "e-cited", "quote": "support group"}],
            },
            raw_text="{}",
        )

    ctx.core = SimpleNamespace(complete=complete)
    ctrl = SufficiencyController(
        ctx,
        RetrievalMetadata(),
        RetrievalPlan(query="What LGBTQ+ events has Caroline participated in?"),
        "_default",
    )
    ctrl.items = [
        EvidenceItem(
            id="e-other",
            text="Caroline: Random chatter.",
            source_kind="conversation_record",
            tenant_id="_default",
            role="user",
        ),
        EvidenceItem(
            id="e-cited",
            text="Caroline: I went to a support group and a pride parade.",
            source_kind="conversation_record",
            tenant_id="_default",
            role="user",
        ),
    ]
    dec = SufficiencyDecision(
        state="PARTIALLY_ANSWERABLE",
        requirements=[
            RequirementSupport(
                requirement_id="documented_items",
                status="SUPPORTED",
                citations=[Citation(evidence_id="e-cited", quote="support group")],
            )
        ],
        basis="semantic",
        fingerprint="fp-reason",
        reason="ok",
    )
    ans = ctrl.answer(dec, terminal=True)
    assert ans is not None and "support group, pride parade" in ans and "concert" not in ans
    first_msc = ctx.frontier.answer.call_args_list[0].kwargs["msc"]
    assert first_msc.index("e-cited") < first_msc.index("e-other")
    assert '"cited_evidence_ids": ["e-cited"]' in first_msc
    retry_sys = ctx.frontier.answer.call_args_list[1].kwargs["system_prompt"]
    assert "'concert' is not an LGBTQ+ event" in retry_sys
    assert ctx.frontier.answer.call_args_list[1].kwargs["allow_need_more"] is False


def test_semantic_conflict_requires_confirmation_at_high_temperature(monkeypatch):
    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    ctx.cfg.core_model.temperature = 1.0
    ctx.frontier.answer = Mock(return_value=FrontierVerdict("ANSWER", answer="3"))
    ctx.frontier.plan = Mock(return_value=None)
    ctx.control_plane = SimpleNamespace(search_session_events=lambda *a, **k: [])
    l2_item = EvidenceItem(
        id="e-kids",
        text="Melanie: Photo of three children playing on the beach.",
        source_kind="conversation_record",
        tenant_id="_default",
        role="user",
        source={"event_id": "evt-k", "session_id": "s010", "turn_idx": 0},
    )
    l2_ctx = ConversationContext(text=l2_item.text, items=[l2_item], sources=[{"event_id": "evt-k"}])
    suff_calls = {"n": 0}

    def complete(**kw):
        payload = json.loads(kw["user_prompt"])
        if "answer" in payload:
            return CompletionResult(
                output={"supported": True, "citations": [{"evidence_id": "e-kids", "quote": "three children"}]},
                raw_text="{}",
            )
        if "question_spans" in str(kw.get("schema", "")).lower() or "decompose" in kw.get("system_prompt", "").lower():
            return CompletionResult(output={"question_spans": [payload["question"]]}, raw_text="{}")
        suff_calls["n"] += 1
        # First semantic assessment falsely reports CONTRADICTED; confirmation resolves to SUPPORTED.
        if suff_calls["n"] == 1:
            return CompletionResult(
                output={
                    "requirements": [
                        {
                            "requirement_id": r["id"],
                            "status": "CONTRADICTED" if r["id"] == "question" else "SUPPORTED",
                            "citations": [{"evidence_id": "e-kids", "quote": "three children"}],
                        }
                        for r in payload["requirements"]
                    ]
                },
                raw_text="{}",
            )
        return CompletionResult(
            output={
                "requirements": [
                    {
                        "requirement_id": r["id"],
                        "status": "SUPPORTED" if r["id"] == "documented_items" else "MISSING",
                        "citations": [{"evidence_id": "e-kids", "quote": "three children"}]
                        if r["id"] == "documented_items"
                        else [],
                    }
                    for r in payload["requirements"]
                ]
            },
            raw_text="{}",
        )

    ctx.core = SimpleNamespace(complete=complete)
    monkeypatch.setattr(MemoryTools, "current_session_search", lambda *_: ConversationContext())
    monkeypatch.setattr(MemoryTools, "past_session_search", lambda *_: l2_ctx)
    monkeypatch.setattr(MemoryTools, "facts_search", lambda *_: ([], 0))
    monkeypatch.setattr(MemoryTools, "semantic_memory_search", lambda *_: ([], 0))
    monkeypatch.setattr(MemoryTools, "graph_search", lambda *_: ([], 0))
    result = run_query(ctx, session_id=None, query="How many children does Melanie have?")
    assert result.answer.startswith("3, ")
    assert suff_calls["n"] >= 2


def test_frontier_plan_retries_once_on_schema_validation_error():
    from engram.retrieval.domain import AnswerabilityState, EvidenceAssessment
    from engram.retrieval.frontier_tools import plan_next_tool
    from engram.retrieval.orchestrator import RetrievalMetadata
    from engram.retrieval.planner import AdaptivePlanner

    ctx = _context(DirectRepository(), RecordingFrontier())
    bad = {
        "name": "past_session_search",
        "arguments": {"entity_hints": ["Caroline"], "reason": "misplaced inside arguments"},
    }
    good = {
        "name": "past_session_search",
        "arguments": {"entity_hints": ["Caroline"], "search_terms": ["accident"]},
        "reason": "Search past sessions for Caroline.",
    }
    ctx.frontier.plan_retrieval = Mock(
        side_effect=[
            CompletionResult(bad, json.dumps(bad), tokens_in=10, tokens_out=5),
            CompletionResult(good, json.dumps(good), tokens_in=12, tokens_out=6),
        ]
    )
    md = RetrievalMetadata()
    plan = AdaptivePlanner().plan("How did Caroline feel after the accident?")
    updated = plan_next_tool(
        ctx,
        md,
        plan,
        "past_session_search",
        session_context="",
        assessment=EvidenceAssessment(state=AnswerabilityState.INSUFFICIENT_EVIDENCE),
    )
    assert updated.search_terms == ["accident"]
    assert md.degraded_sources == []
    assert md.tool_calls[-1]["status"] == "ok"
    assert ctx.frontier.plan_retrieval.call_count == 2


def test_sufficiency_drops_stray_empty_quote_citations_without_degrading():
    from engram.retrieval.orchestrator import RetrievalMetadata
    from engram.retrieval.sufficiency import OutputReview, SupportReview

    # Stray empty-quote citation alongside a valid citation should not crash validation.
    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    md = RetrievalMetadata()
    plan = RetrievalPlan(query="What kind of art does Caroline make?", entity_hints=["Caroline"])
    ctrl = SufficiencyController(ctx, md, plan, "_default")
    item = EvidenceItem(
        id="event:evt-art:user:1",
        text="Caroline: I've been trying out abstract art recently.",
        source_kind="conversation_record",
        tenant_id="_default",
        role="user",
        source={"event_id": "evt-art", "session_id": "s1", "turn_idx": 1},
    )
    ctx.core = SimpleNamespace(
        complete=Mock(
            return_value=CompletionResult(
                output={
                    "analysis": "Caroline states she tries out abstract art.",
                    "requirements": [
                        {
                            "requirement_id": r.id,
                            "status": "SUPPORTED",
                            "citations": [
                                {"evidence_id": "event:evt-art:user:1", "quote": "abstract art"},
                                {"evidence_id": "event:evt-8:user:8", "quote": ""},
                            ],
                        }
                        for r in ctrl.requirements
                    ],
                },
                raw_text="{}",
            )
        )
    )
    dec = ctrl.assess([item], "L2")
    assert dec.state == "PARTIALLY_ANSWERABLE"
    assert md.degraded_sources == []

    # An all-empty citation list still downgrades to UNKNOWN (never fabricates support).
    ctrl2 = SufficiencyController(ctx, RetrievalMetadata(), plan, "_default")
    ctx.core = SimpleNamespace(
        complete=Mock(
            return_value=CompletionResult(
                output={
                    "requirements": [
                        {
                            "requirement_id": r.id,
                            "status": "SUPPORTED",
                            "citations": [{"evidence_id": "event:evt-8:user:8", "quote": "   "}],
                        }
                        for r in ctrl2.requirements
                    ]
                },
                raw_text="{}",
            )
        )
    )
    dec2 = ctrl2.assess([item], "L2")
    assert dec2.state == "INSUFFICIENT_EVIDENCE"

    # Both SupportReview and OutputReview expose analysis first and clip oversized text safely.
    assert list(SupportReview.model_json_schema()["properties"])[0] == "analysis"
    assert list(OutputReview.model_json_schema()["properties"])[0] == "analysis"
    assert len(SupportReview(analysis="x" * 900, requirements=[]).analysis) == 600
    assert len(OutputReview(analysis="y" * 900, supported=False, citations=[]).analysis) == 600


def test_non_terminal_rejection_reason_propagates_to_subsequent_generation():
    from engram.retrieval.orchestrator import RetrievalMetadata
    from engram.retrieval.sufficiency import Citation, RequirementSupport, SufficiencyDecision

    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    md = RetrievalMetadata()
    plan = RetrievalPlan(query="Would Melanie go on another roadtrip soon?", entity_hints=["Melanie"])
    ctrl = SufficiencyController(ctx, md, plan, "_default")
    item = EvidenceItem(
        id="e-trip",
        text="Melanie: That roadtrip this past weekend was scary; my son got into an accident.",
        source_kind="conversation_record",
        tenant_id="_default",
        role="user",
        source={"event_id": "evt-t", "session_id": "s18", "turn_idx": 0},
    )
    ctrl.items = [item]
    ctx.frontier.answer = Mock(
        side_effect=[
            FrontierVerdict("ANSWER", answer="Likely yes"),
            FrontierVerdict("ANSWER", answer="Likely no"),
        ]
    )
    ctx.core = SimpleNamespace(
        complete=Mock(
            side_effect=[
                CompletionResult(
                    output={
                        "analysis": "Most recent roadtrip involved a scary accident.",
                        "supported": False,
                        "citations": [{"evidence_id": "e-trip", "quote": "roadtrip this past weekend was scary"}],
                        "reason": "Most recent roadtrip went badly; 'Likely yes' contradicts recent evidence.",
                    },
                    raw_text="{}",
                ),
                CompletionResult(
                    output={
                        "analysis": "Likely no aligns with the recent roadtrip accident.",
                        "supported": True,
                        "citations": [{"evidence_id": "e-trip", "quote": "roadtrip this past weekend was scary"}],
                        "reason": "Supported by recent scary accident.",
                    },
                    raw_text="{}",
                ),
            ]
        )
    )
    dec_l2 = SufficiencyDecision(
        state="ANSWERABLE",
        requirements=[
            RequirementSupport(
                requirement_id="question",
                status="SUPPORTED",
                citations=[Citation(evidence_id="e-trip", quote="roadtrip this past weekend was scary")],
            )
        ],
        basis="semantic",
        fingerprint="fp-l2",
        reason="ok",
    )
    assert ctrl.answer(dec_l2, terminal=False) is None
    dec_l3 = dec_l2.model_copy(update={"fingerprint": "fp-l3"})
    ans = ctrl.answer(dec_l3, terminal=True)
    assert ans == "Likely no"
    second_sys = ctx.frontier.answer.call_args_list[1].kwargs["system_prompt"]
    assert "Likely yes" in second_sys
    assert "contradicts recent evidence" in second_sys
    assert "Return NEED_MORE if the supported scope cannot be answered." not in second_sys


def test_retrieval_config_accepts_conversation_candidates_up_to_80():
    from engram.config import RetrievalConfig

    cfg = RetrievalConfig(conversation_candidates=60)
    assert cfg.conversation_candidates == 60


def test_how_long_ago_omits_year_subtraction_date_math_notes():
    from engram.retrieval.orchestrator import RetrievalMetadata
    from engram.retrieval.sufficiency import Citation, RequirementSupport, SufficiencyDecision

    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    md = RetrievalMetadata()
    plan = RetrievalPlan(query="How long ago was Caroline's 18th birthday?", entity_hints=["Caroline"])
    ctrl = SufficiencyController(ctx, md, plan, "_default")
    item = EvidenceItem(
        id="e-bday",
        text="[10:37 am on 27 June, 2023] Caroline: A friend made it for my 18th birthday ten years ago.",
        source_kind="conversation_record",
        tenant_id="_default",
        role="user",
        timestamp="2023-06-27T10:37:00+00:00",
        source={"event_id": "evt-b", "session_id": "s4", "turn_idx": 8},
    )
    ctrl.items = [item]
    ctx.frontier.answer = Mock(return_value=FrontierVerdict("ANSWER", answer="10 years ago"))
    ctx.core = SimpleNamespace(
        complete=Mock(
            return_value=CompletionResult(
                output={
                    "analysis": "Caroline says her 18th birthday was ten years ago.",
                    "supported": True,
                    "citations": [{"evidence_id": "e-bday", "quote": "my 18th birthday ten years ago"}],
                    "reason": "Direct match.",
                },
                raw_text="{}",
            )
        )
    )
    dec = SufficiencyDecision(
        state="ANSWERABLE",
        requirements=[
            RequirementSupport(
                requirement_id="question",
                status="SUPPORTED",
                citations=[Citation(evidence_id="e-bday", quote="my 18th birthday ten years ago")],
            )
        ],
        basis="semantic",
        fingerprint="fp-bday",
        reason="ok",
    )
    assert ctrl.answer(dec, terminal=False) == "10 years ago"
    msc = ctx.frontier.answer.call_args.kwargs["msc"]
    assert "date_math_notes" not in msc
    assert "2013" not in msc


def test_output_review_retries_once_on_schema_validation_error():
    from engram.retrieval.orchestrator import RetrievalMetadata
    from engram.retrieval.sufficiency import Citation, RequirementSupport, SufficiencyDecision

    ctx = _context(DirectRepository(), RecordingFrontier())
    ctx.cfg.retrieval.quality_mode = "enforce"
    md = RetrievalMetadata()
    plan = RetrievalPlan(query="Would Caroline likely have classic books?", entity_hints=["Caroline"])
    ctrl = SufficiencyController(ctx, md, plan, "_default")
    item = EvidenceItem(
        id="e-books",
        text="Caroline: I collect classic children's books.",
        source_kind="conversation_record",
        tenant_id="_default",
        role="user",
        source={"event_id": "evt-bk", "session_id": "s6", "turn_idx": 9},
    )
    ctrl.items = [item]
    ctx.frontier.answer = Mock(return_value=FrontierVerdict("ANSWER", answer="Yes"))
    ctx.core = SimpleNamespace(
        complete=Mock(
            side_effect=[
                CompletionResult(
                    output={
                        "analysis": "bad quote split",
                        "likely yes": "stray key from unescaped quotes",
                        "supported": True,
                        "citations": [{"evidence_id": "e-books", "quote": "classic children's books"}],
                    },
                    raw_text="{}",
                ),
                CompletionResult(
                    output={
                        "analysis": "Caroline collects classic children's books.",
                        "supported": True,
                        "citations": [{"evidence_id": "e-books", "quote": "classic children's books"}],
                        "reason": "Supported.",
                    },
                    raw_text="{}",
                ),
            ]
        )
    )
    dec = SufficiencyDecision(
        state="ANSWERABLE",
        requirements=[
            RequirementSupport(
                requirement_id="question",
                status="SUPPORTED",
                citations=[Citation(evidence_id="e-books", quote="classic children's books")],
            )
        ],
        basis="semantic",
        fingerprint="fp-books",
        reason="ok",
    )
    assert ctrl.answer(dec, terminal=False) == "Yes"
    assert md.degraded_sources == []
    assert ctx.core.complete.call_count == 2



