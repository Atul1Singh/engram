from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

from engram.retrieval.tools import MemoryTools


IDS = ("f3d8d454-f943-4536-a608-ba7015b135df", "2318817c-bd7f-49a8-a987-0ef7faea36ce")
MATCH = "[10:00 am on 11 June, 2023] Nia: I got a puppy two weeks ago! Her name's Miso."


@pytest.mark.parametrize(
    ("question", "first", "second", "second_tenant", "expected"),
    [
        ("When did Nia get Miso?", MATCH, "Nia: Miso is adorable.", "tenant", True),
        ("When did Nia adopt Miso?", "Nia: I adopted Miso yesterday.", "Nia: Miso is adorable.", "tenant", True),
        ("What is Miso like?", MATCH, "Nia: Miso is adorable.", "tenant", False),
        ("When did Nia get Miso?", MATCH, "Nia: I got Miso last Friday.", "tenant", False),
        ("When did Nia get Miso?", MATCH.replace("Nia:", "Mara:"), "Nia: Miso is adorable.", "tenant", False),
        ("When did Nia get Miso?", MATCH, "Nia: Miso is adorable.", "other", False),
        ("When did Nia get Miso?", "Nia: I got a puppy. My friend named her puppy Miso.", "Nia: Miso is cute.", "tenant", False),
        ("When did Nia get Miso?", "Nia: I never got Miso.", "Nia: Miso is adorable.", "tenant", False),
        ("When did Nia get Miso?", "Nia: I got Miso's collar yesterday.", "Nia: Miso is adorable.", "tenant", False),
        ("When did Nia get Miso?", "Nia: I got Miso a collar yesterday.", "Nia: Miso is adorable.", "tenant", False),
    ],
)
def test_ambiguous_alias_only_uses_a_unique_direct_acquisition_turn(
    question, first, second, second_tenant, expected
):
    by_id = dict(zip(map(UUID, IDS), ("one", "two"), strict=True))
    events = {key: {"event_id": key, "tenant_id": t, "session_id": "past",
                    "event_type": "INGEST", "payload": {"turn_pair": {"user": {"content": v, "turn_idx": 2}}}}
              for key, v, t in [("one", first, "tenant"), ("two", second, second_tenant)]}
    lookup = Mock(side_effect=lambda identity, *, tenant_id: SimpleNamespace(
        tenant_id=tenant_id, canonical_name="Miso", origin_event_id=by_id[identity], memory_type="ENTITY",
    ))
    getter = Mock(side_effect=lambda key, *, tenant_id: events[key])
    ctx = SimpleNamespace(control_plane=SimpleNamespace(get_event=getter),
                          repository=lambda: SimpleNamespace(get_memory=lookup))
    result = MemoryTools(ctx, tenant_id="tenant", session_id=None).unique_acquisition_turn(question, "Miso", IDS)
    assert bool(result) is expected
    if result:
        assert result[0].text == first
        assert result[0].source["event_id"] == "one"
