"""Regressions from real LongMemEval ingestion and graph failures."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engram.ingest.provenance import bind_source_references, validate_extraction
from engram.ingest.worker import _call_extract
from engram.models.core import CompletionResult, CoreModelError
from engram.retrieval.domain import RetrievalPlan
from engram.retrieval.orchestrator import AmbiguousEntityReferenceError, _resolve_subject_ids
from engram.retrieval.tools import MemoryTools


def test_source_reference_uses_original_message_and_keeps_validator_strict():
    sources = {"user": {"content": "Paris, then Paris.", "timestamp": "2023-01-01", "turn_idx": 4}}
    raw = {"triplets": [{"subject": "Alice", "source_span": {"role": "user", "quote": "Paris"}}]}
    with pytest.raises(ValueError, match="exact start"):
        validate_extraction(raw, sources)
    repaired = bind_source_references(raw, sources)["triplets"][0]
    assert repaired["source_span"] == {
        "role": "user",
        "quote": "Paris, then Paris.",
        "start": 0,
        "end": 18,
        "turn_idx": 4,
    }
    assert repaired["subject"] == "Alice"
    with pytest.raises(ValueError):
        bind_source_references({"triplets": [{"source_span": {"source_ref": "invented"}}]}, sources)


def test_source_binding_never_accepts_a_fabricated_quote():
    with pytest.raises(ValueError, match="exact original"):
        bind_source_references(
            {"triplets": [{"source_span": {"role": "user", "quote": "invented"}}]},
            {"user": {"content": "Actual original"}},
        )


def test_extraction_corrects_invalid_coordinates_with_bounded_repair():
    core = Mock()
    core.complete.side_effect = [
        CompletionResult(
            {"triplets": [{"source_span": {"role": "user", "quote": "invented"}}]}, "{}"
        ),
        CompletionResult({"triplets": [{"source_span": {"source_ref": "user"}}]}, "{}"),
    ]
    ctx = SimpleNamespace(
        core=core, cfg=SimpleNamespace(core_model=SimpleNamespace(max_tokens=2048))
    )
    result = _call_extract(
        ctx,
        {"user": "actual", "assistant": ""},
        session_context=None,
        source_context={"user": {"content": "actual"}},
    )
    assert core.complete.call_count == 2
    assert result["triplets"][0]["source_span"]["quote"] == "actual"
    assert core.complete.call_args.kwargs["max_tokens"] == 8192


def test_truncated_extraction_gets_more_output_budget():
    core = Mock()
    core.complete.side_effect = [
        CoreModelError("could not parse JSON"),
        CompletionResult({"triplets": []}, "{}"),
    ]
    ctx = SimpleNamespace(
        core=core, cfg=SimpleNamespace(core_model=SimpleNamespace(max_tokens=2048))
    )
    assert (
        _call_extract(ctx, {"user": "actual", "assistant": ""}, session_context=None)["triplets"]
        == []
    )
    assert core.complete.call_args.kwargs["max_tokens"] == 8192


def test_graph_can_explore_ambiguous_seeds_without_picking_one_identity():
    repository = SimpleNamespace(
        resolve_aliases=Mock(return_value=[{"entity_id": "alice-1"}, {"entity_id": "alice-2"}])
    )
    plan = RetrievalPlan(query="Who worked with Alice?", entity_hints=["Alice"])
    with pytest.raises(AmbiguousEntityReferenceError):
        _resolve_subject_ids(repository, plan, tenant_id="tenant")
    graph = SimpleNamespace(run_template=Mock(return_value=[]))
    ctx = SimpleNamespace(
        neo4j=graph,
        repository=lambda: repository,
        cfg=SimpleNamespace(retrieval=SimpleNamespace(graph_max_hops=2, graph_timeout_seconds=2)),
    )
    tools = MemoryTools(ctx, tenant_id="tenant", session_id=None)
    assert tools.graph_search(plan) == ([], 0)
    assert tools.diagnostics["seed_groups"] == [["alice-1", "alice-2"]]
    assert tools.diagnostics["ambiguous_aliases"] == {"Alice": 2}


def test_alias_expansion_is_bounded_and_disclosed():
    repository = SimpleNamespace(
        resolve_aliases=lambda **_: [{"entity_id": str(i)} for i in range(250)]
    )
    diagnostic = {}
    ids = _resolve_subject_ids(
        repository,
        RetrievalPlan(query="Alice?", entity_hints=["Alice"]),
        tenant_id="tenant",
        allow_ambiguous=True,
        diagnostics=diagnostic,
    )
    assert len(ids) == 200 and diagnostic["alias_seed_limit_reached"]
