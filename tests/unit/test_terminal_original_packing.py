from engram import tokens
from engram.retrieval.sufficiency import EvidenceItem, evidence_identity, pack_items, render_items


def test_recovered_original_can_survive_exact_lexical_matching_at_exhaustion():
    original = EvidenceItem(id="original", tenant_id="t", role="user", source_kind="conversation_record",
                            text="Nia: Researching neighborhood libraries.")
    vague = EvidenceItem(id="vague", tenant_id="t", role="user", source_kind="conversation_record",
                         text="Nia: I was about to do some research.")
    budget = max(tokens.count_tokens(render_items([item])) for item in (original, vague))
    question = "What did Nia research?"
    selected, _ = pack_items([original, vague], question, budget)
    assert [item.id for item in selected] == ["vague"]

    selected, _ = pack_items([original, vague], question, budget, preferred_ids={"original"})
    assert [item.id for item in selected] == ["original"]

    selected, _ = pack_items([original, vague], question, budget, preferred_ids={"original"},
                             supported={evidence_identity(vague): {"question"}})
    assert [item.id for item in selected] == ["vague"]
