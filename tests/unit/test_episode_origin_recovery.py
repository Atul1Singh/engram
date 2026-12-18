from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

from engram.retrieval.domain import DiscoveryCandidate, RetrievalPlan, VerifiedEvidence
from engram.retrieval.orchestrator import _hydrate_typed_repository
from engram.retrieval.tools import MemoryTools


MEMORY = "19c47c67-75bf-4a57-aa13-9f03d073f775"
TURN = "[10:00 am on 11 June, 2023] Nia: I researched public libraries."
PLAN = RetrievalPlan(query="What did Nia research?", entity_hints=["Nia"])
BODY = f"User: {TURN}\nAssistant: "


@pytest.mark.parametrize(("origin", "tenant", "expected"), [
    ("evt-real", "tenant", "evt-real"),
    ("different-event", "tenant", None),
    ("evt-real", "other", None),
])
def test_episode_hydration_preserves_only_matching_tenant_lineage(origin, tenant, expected):
    repository = SimpleNamespace(get_current_state=Mock(return_value=SimpleNamespace(
        node=SimpleNamespace(tenant_id=tenant, memory_type="EPISODE", origin_event_id=origin, revision=1),
        current_version=SimpleNamespace(tenant_id=tenant, memory_id=UUID(MEMORY), source_event_id="evt-real", body=BODY),
        claims=[],
    )))
    candidate = DiscoveryCandidate(memory_id=MEMORY, tenant_id="tenant")
    result, = _hydrate_typed_repository(repository, [candidate], PLAN, tenant_id="tenant")
    assert result.model_extra.get("episode_source_event_id") == expected


@pytest.mark.parametrize(("record_tenant", "turn", "expected"), [
    ("tenant", TURN, True),
    ("other", TURN, False),
    ("tenant", TURN.replace("Nia:", "Mara:"), False),
])
def test_original_action_comes_from_exact_tenant_episode_turn(record_tenant, turn, expected):
    getter = Mock(return_value={"tenant_id": record_tenant, "event_id": "evt-real", "event_type": "INGEST",
                                "session_id": "earlier", "payload": {"turn_pair": {"user": {
                                    "content": turn, "turn_idx": 2, "timestamp": "2023-06-11T10:00:00+00:00",
                                }}}})
    tools = MemoryTools(SimpleNamespace(control_plane=SimpleNamespace(get_event=getter)),
                        tenant_id="tenant", session_id="current")
    rows = [VerifiedEvidence(memory_id=MEMORY, tenant_id="tenant", text=BODY,
                             episode_source_event_id="evt-real")]
    result = tools.original_action_turns(PLAN, rows)
    getter.assert_called_once_with("evt-real", tenant_id="tenant")
    assert bool(result) is expected
    if result:
        assert result[0].text == TURN and result[0].role == "user"
        assert result[0].source["event_id"] == "evt-real"
