"""Opt-in requirement-controlled cascade using the native retrieval adapters."""

from __future__ import annotations

import re
import time

from engram.models.budget import BudgetExceededError, check_deadline
from engram.models.usage import QueryTokenUsage
from engram.retrieval.cascade import _stage, _try_conversation_answer, parametric_allowed
from engram.retrieval.domain import AnswerabilityState, EvidenceAssessment
from engram.retrieval.evidence import EvidenceGate
from engram.retrieval.frontier_tools import plan_next_tool
from engram.retrieval.planner import AdaptivePlanner
from engram.retrieval.sufficiency import POLICY_VERSION, SufficiencyController, canonical_items
from engram.retrieval.tools import ConversationContext, MemoryTools
from engram.tenancy import current_tenant_id


def run_quality_cascade(ctx, *, session_id, query, session_context, max_depth, on_step):
    from engram.retrieval.orchestrator import (
        AmbiguousEntityReferenceError,
        CanonicalRepositoryUnavailableError,
        QueryResult,
        RetrievalMetadata,
        _dedupe_verified,
        _notify_step,
    )

    started = time.perf_counter()
    md = RetrievalMetadata(
        quality_policy=POLICY_VERSION,
        token_usage=QueryTokenUsage.from_request(query, session_context),
    )
    plan = (ctx.planner or AdaptivePlanner()).plan(
        query, session_context=session_context, core=None
    )
    tenant = current_tenant_id()
    controller = SufficiencyController(ctx, md, plan, tenant)
    tools = MemoryTools(ctx, tenant_id=tenant, session_id=session_id)
    cap = {"L0": 0, "SESSION": 1, "L1": 1, "L2": 2, "L3": 3, "L4": 3}[
        str(max_depth or ctx.cfg.retrieval.max_depth).upper()
    ]
    all_items, verified = [], []
    decision = None
    best_decision = None
    best_items = None
    ambiguous_error = None
    context_text = ""
    md.temporal_scope = plan.temporal_scope.model_dump(mode="json")
    assessment = EvidenceAssessment(
        state=AnswerabilityState.INSUFFICIENT_EVIDENCE,
        missing_evidence=["complete question support"],
    )

    def finish(answer, state, reason):
        md.answerability_state, md.stop_reason = state, reason
        md.answer_mode = (
            "supported-quality"
            if state in {"ANSWERABLE", "PARTIALLY_ANSWERABLE"}
            else "evidence-terminal"
        )
        if decision and decision.basis == "deterministic-exact" and state == "ANSWERABLE":
            md.answer_mode = "deterministic-canonical"
        md.latency_ms["total"] = (time.perf_counter() - started) * 1000
        md.verified_evidence = len(verified)
        md.nodes_retrieved = len(verified)
        _notify_step(on_step, md, "answer")
        return QueryResult(answer, md, state, verified)

    _stage(md, "L0", on_step)
    allowed = parametric_allowed(query, plan) and not session_context and not session_id
    md.l0_decision = "TRY_PARAMETRIC" if allowed and not ctx.cfg.retrieval.l0_skip else "CONTINUE"
    if md.l0_decision == "TRY_PARAMETRIC":
        answer = _try_conversation_answer(
            ctx,
            md,
            query=query,
            context=ConversationContext(),
            stage="L0",
            general_allowed=True,
            on_step=on_step,
        )
        if answer:
            return answer

    stages = []
    if cap >= 1:
        stages.append(
            ("L1", "current_session_search", lambda: tools.current_session_search(session_context))
        )
        if session_id and ctx.control_plane is not None:
            stages.append(
                (
                    "L1",
                    "current_session_search_postgresql",
                    lambda: tools.current_session_originals(plan),
                )
            )
    if cap >= 2:
        stages.append(("L2", "past_session_search", lambda: tools.past_session_search(plan)))
    if cap >= 3 and ctx.repository() is not None:
        stages.extend(
            (level, name, None)
            for level, name in (
                ("L3_FACTS", "facts_search"),
                ("L3_VECTOR", "semantic_memory_search"),
                ("L3_GRAPH", "graph_search"),
            )
        )
    for level, name, call in stages:
        try:
            check_deadline()
        except BudgetExceededError:
            return finish(
                "The response deadline was reached before enough supporting information could be checked.",
                "INSUFFICIENT_EVIDENCE",
                "query-deadline",
            )
        if not md.levels_visited or md.levels_visited[-1] != level:
            _stage(md, level, on_step)
        if name in {
            "past_session_search",
            "facts_search",
            "semantic_memory_search",
            "graph_search",
        }:
            plan = plan_next_tool(
                ctx, md, plan, name, session_context=context_text, assessment=assessment
            )
        trace = {"name": name, "status": "ok"}
        md.tool_calls.append(trace)
        stamp = time.perf_counter()
        try:
            result = call() if call else getattr(tools, name)(plan)
            if isinstance(result, ConversationContext):
                all_items.extend(result.items)
                context_text += "\n" + result.text
                md.source_records.extend(result.sources)
                md.degraded_sources.extend(result.degraded)
                trace["records"] = len(result.sources)
            else:
                rows, count = result
                verified = _dedupe_verified([*verified, *rows])
                all_items.extend(canonical_items(rows, tenant))
                md.candidates_discovered += count
                trace["records"] = len(rows)
                if name in {"facts_search", "semantic_memory_search"}:
                    trace.update(tools.diagnostics)
                # Retain deterministic conflict detection outside model control.
                checked = (ctx.evidence_gate or EvidenceGate()).assess(plan, verified)
                if checked.state == AnswerabilityState.CONFLICTING_EVIDENCE:
                    md.conflicts = checked.conflicts
                    return finish(
                        "The stored sources conflict, so I cannot give one unqualified answer.",
                        "CONFLICTING_EVIDENCE",
                        "conflicting-canonical-evidence",
                    )
        except AmbiguousEntityReferenceError as error:
            if (
                level == "L3_FACTS" and not md.degraded_sources
                and controller.assessments < ctx.cfg.retrieval.sufficiency_max_assessments
                and controller.generations < 2
            ):
                try:
                    check_deadline()
                    turns = tools.unique_acquisition_turn(query, error.alias, error.candidate_ids)
                except (AttributeError, TypeError, KeyError, AssertionError):
                    raise
                except Exception:
                    turns = []
                if turns:
                    checked = controller.assess([*turns, *controller.items], level)
                    required_sources = {turns[0].id, turns[-1].id}
                    assessment_sources = {c.evidence_id for r in checked.requirements for c in r.citations}
                    if checked.state == "ANSWERABLE" and required_sources <= assessment_sources:
                        answer = controller.answer(checked, preserve_reported_period=True)
                        if answer and required_sources <= {c["evidence_id"] for c in md.declared_support}:
                            return finish(answer, checked.state, "sufficient-at-" + level)
                        md.declared_support = []
            trace.update(
                status="ambiguous",
                alias=error.alias,
                candidates=len(error.candidate_ids),
            )
            if ambiguous_error is None:
                ambiguous_error = error
            continue
        except (AttributeError, TypeError, KeyError, AssertionError):
            # Engine defects must surface as failed evaluations, rather than
            # masquerading as an ordinary unavailable search dependency.
            raise
        except Exception as error:
            trace.update(status="unavailable", error=type(error).__name__)
            md.degraded_sources.append(name)
            if isinstance(error, CanonicalRepositoryUnavailableError):
                break
            continue
        finally:
            md.latency_ms[name] = (time.perf_counter() - stamp) * 1000
        controller.prepare()
        decision = controller.assess(all_items, level, expanded_terms=tuple(plan.search_terms))
        assessment = EvidenceAssessment(
            state=AnswerabilityState(decision.state),
            verified_evidence=verified,
            missing_evidence=[
                r.requirement_id for r in decision.requirements if r.status != "SUPPORTED"
            ],
            reason=decision.reason,
        )
        md.missing_evidence = assessment.missing_evidence
        _notify_step(on_step, md, "sufficiency")
        if decision.state == "CONFLICTING_EVIDENCE":
            if (
                decision.basis == "semantic"
                and controller.assessments < ctx.cfg.retrieval.sufficiency_max_assessments
                and float(getattr(ctx.cfg.core_model, "temperature", 0.0) or 0.0) >= 0.8
            ):
                confirmed = controller.assess(
                    all_items,
                    level,
                    expanded_terms=tuple(plan.search_terms),
                    bypass_memo=True,
                )
                decision = confirmed
                assessment = EvidenceAssessment(
                    state=AnswerabilityState(decision.state),
                    verified_evidence=verified,
                    missing_evidence=[
                        r.requirement_id for r in decision.requirements if r.status != "SUPPORTED"
                    ],
                    reason=decision.reason,
                )
                md.missing_evidence = assessment.missing_evidence
            if decision.state == "CONFLICTING_EVIDENCE":
                return finish(
                    "The supporting sources conflict. I cannot resolve them into one reliable answer.",
                    decision.state,
                    "conflicting-source-evidence",
                )
        if decision.state in {"ANSWERABLE", "PARTIALLY_ANSWERABLE"} and (
            best_decision is None
            or decision.state == "ANSWERABLE"
            or best_decision.state != "ANSWERABLE"
        ):
            best_decision = decision
            best_items = list(controller.items)
        defer_l1 = (
            level == "L1"
            and cap >= 2
            and bool(session_id)
            and ctx.control_plane is not None
            and plan.intent.value == "semantic"
            and not re.search(
                r"\b(?:just|right now|today|tonight|this session|this conversation|above|earlier here|mentioned here)\b",
                query,
                re.I,
            )
        )
        if not defer_l1 and (answer := controller.answer(decision)):
            return finish(answer, decision.state, "sufficient-at-" + level)
    if decision and (answer := controller.answer(decision, terminal=True)):
        return finish(answer, decision.state, "supported-at-exhaustion")
    if (
        best_decision is not None
        and best_decision is not decision
        and best_items is not None
        and (decision is None or decision.state == "INSUFFICIENT_EVIDENCE")
    ):
        previous_items = controller.items
        controller.items = best_items
        if answer := controller.answer(best_decision, terminal=True):
            decision = best_decision
            return finish(answer, best_decision.state, "supported-at-exhaustion")
        controller.items = previous_items
    if (
        cap >= 3 and decision and decision.state == "INSUFFICIENT_EVIDENCE"
        and controller.assessments < ctx.cfg.retrieval.sufficiency_max_assessments
        and controller.generations < 2 and not md.degraded_sources
    ):
        try:
            check_deadline()
            originals = tools.original_action_turns(controller.plan, verified)
        except (BudgetExceededError, OSError):
            originals = []
        if originals:
            recovered = controller.assess([*originals, *controller.items], "L3_VECTOR",
                                          preferred_ids={item.id for item in originals})
            if recovered.state == "CONFLICTING_EVIDENCE":
                return finish(
                    "The supporting sources conflict. I cannot resolve them into one reliable answer.",
                    recovered.state,
                    "conflicting-source-evidence",
                )
            if recovered.state == "ANSWERABLE" and (answer := controller.answer(recovered)):
                return finish(answer, recovered.state, "supported-at-exhaustion")
    if (
        best_decision is None
        and cap >= 2
        and decision
        and decision.state == "INSUFFICIENT_EVIDENCE"
        and controller.items
        and controller.assessments < ctx.cfg.retrieval.sufficiency_max_assessments
        and controller.generations < 2
        and not md.degraded_sources
        and float(getattr(ctx.cfg.core_model, "temperature", 0.0) or 0.0) >= 0.8
    ):
        from engram.retrieval.tools import _POSSESSIVE_RE, _lexical_words, _stem_word

        entity_words = [w for w in _lexical_words(" ".join(plan.entity_hints))]
        entity_set = set(entity_words)
        topical_words = [w for w in _lexical_words(query) if w not in entity_set]
        topical_stems = {_stem_word(w) for w in topical_words}
        has_candidate = False
        for item in controller.items:
            if not item.text:
                continue
            low = _POSSESSIVE_RE.sub("", item.text.casefold())
            if entity_words and not any(re.search(r"\b" + re.escape(e) + r"\b", low) for e in entity_words):
                continue
            if topical_words:
                toks = set(re.findall(r"[^\W_]+", low))
                if not (toks & set(topical_words) or {_stem_word(t) for t in toks} & topical_stems):
                    continue
            has_candidate = True
            break
        if has_candidate:
            recheck_stage = md.levels_visited[-1] if md.levels_visited else "L3_VECTOR"
            rechecked = controller.assess(
                controller.items,
                recheck_stage,
                expanded_terms=tuple(plan.search_terms),
                bypass_memo=True,
            )
            if rechecked.state == "CONFLICTING_EVIDENCE":
                return finish(
                    "The supporting sources conflict. I cannot resolve them into one reliable answer.",
                    rechecked.state,
                    "conflicting-source-evidence",
                )
            if rechecked.state in {"ANSWERABLE", "PARTIALLY_ANSWERABLE"} and (
                answer := controller.answer(rechecked, terminal=True)
            ):
                return finish(answer, rechecked.state, "supported-at-exhaustion")
    if md.degraded_sources:
        return finish(
            "Some retrieval or answer services were unavailable. I could not verify a complete answer.",
            "INSUFFICIENT_EVIDENCE",
            "dependency-unavailable",
        )
    if (
        ambiguous_error is not None
        and not verified
        and not any(
            t.get("name") in {"semantic_memory_search", "graph_search"} and t.get("records", 0) > 0
            for t in md.tool_calls
        )
    ):
        return finish(
            f"I found multiple people or entities named {ambiguous_error.alias}. Please provide more identifying context.",
            "INSUFFICIENT_EVIDENCE",
            "ambiguous-entity-reference",
        )
    return finish(
        "I don't have enough verified information to answer the complete question.",
        "INSUFFICIENT_EVIDENCE",
        "max-depth-reached" if cap < 3 else "cascade-exhausted",
    )
