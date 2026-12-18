from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from engram.models.core import CompletionResult
from engram.retrieval.sufficiency import AnswerRequirement
from engram.retrieval.tools import MemoryTools
from tests.unit.test_alias_acquisition import IDS
from tests.unit.test_quality_pipeline import accepting_core, controller


@pytest.mark.parametrize(("change", "expected"), [
    (None, True), ("other_session", False), ("other_tenant", False),
    ("same_speaker_question", False), ("different_question", False),
    ("different_owner", False), ("coordinate_gap", False),
])
def test_explicit_naming_exchange_recovers_only_adjacent_same_session_evidence(change, expected):
    def event(key, text, index):
        return {"event_id": key, "session_id": "today", "tenant_id": "t", "event_type": "INGEST",
                "payload": {"turn_pair": {"user": {"content": text, "turn_idx": index}}}}

    records = {
        "adoption": event("adoption", "Nia: I just adopted this tiny pup from a shelter last week.", 2),
        "question": event("question", "Sol: What's her name? Does she play with your other dog?", 4),
        "named": event("named", "Nia: Her name is Miso!", 6),
        "other": event("other", "Nia: She's great fun.", 8),
    }
    if change == "other_session":
        records["adoption"]["session_id"] = "yesterday"
    elif change == "other_tenant":
        records["adoption"]["tenant_id"] = "other"
    elif change == "same_speaker_question":
        records["question"] = event("question", "Nia: What's her name?", 4)
    elif change == "different_question":
        records["question"] = event("question", "Sol: What's your favorite park?", 4)
    elif change == "different_owner":
        records["adoption"] = event("adoption", "Mara: I adopted a puppy last week.", 2)
    elif change == "coordinate_gap":
        records["adoption"] = event("adoption", "Nia: I adopted a pup last week.", 0)
    previous = {"named": "question", "question": "adoption"}
    store = SimpleNamespace(
        get_event=Mock(side_effect=lambda key, *, tenant_id: records[key]),
        adjacent_session_events=Mock(side_effect=lambda key, *, tenant_id: [
            {"event_id": previous[key], "turn_idx": records[previous[key]]["payload"]["turn_pair"]["user"]["turn_idx"],
             "anchor_idx": records[key]["payload"]["turn_pair"]["user"]["turn_idx"]}
        ] if key in previous else []),
    )
    repository = SimpleNamespace(get_memory=Mock(side_effect=lambda key, *, tenant_id: SimpleNamespace(
        tenant_id="t", canonical_name="Miso", memory_type="ENTITY",
        origin_event_id="named" if str(key) == IDS[0] else "other",
    )))
    tools = MemoryTools(SimpleNamespace(control_plane=store, repository=lambda: repository),
                        tenant_id="t", session_id=None)
    items = tools.unique_acquisition_turn("When did Nia adopt Miso?", "Miso", IDS)
    assert bool(items) is expected
    if expected:
        assert [i.source["event_id"] for i in items] == ["adoption", "question", "named"]
        assert len({i.bundles[0] for i in items}) == 1


def test_recovered_acquisition_draft_preserves_only_the_reported_period():
    control, item = controller()
    control.requirements = [AnswerRequirement(id="question", question_span="When did Nia adopt Miso?")]
    control.ctx.core = accepting_core(control, item)
    decision = control.assess([item], "L3_FACTS")
    control.ctx.core.complete.return_value = CompletionResult(
        output={"supported": True, "citations": [{"evidence_id": item.id, "quote": item.text}]},
        raw_text="{}", tokens_in=1, tokens_out=1,
    )
    control.ctx.frontier = Mock()
    control.ctx.frontier.answer.return_value = Mock(verdict="ANSWER", answer="The previous week.")
    with patch("engram.retrieval.orchestrator._record_frontier_usage"):
        assert control.answer(decision, preserve_reported_period=True) == "The previous week."
    prompt = control.ctx.frontier.answer.call_args.kwargs["system_prompt"]
    assert "only the reported time or period" in prompt
    assert "without adding a calculated calendar date" in prompt
