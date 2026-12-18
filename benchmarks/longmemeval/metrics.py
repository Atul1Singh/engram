"""Explicit session metrics; ambiguous provenance never implies exact rank."""

from __future__ import annotations

import math
import random


def recall(ranked, gold, *, exact=True, abstention=False):
    if abstention:
        return {"status": "NOT_APPLICABLE_ABSTENTION"}
    gold = set(gold)
    if not gold:
        return {"status": "MISSING_ANNOTATION"}
    ranked = list(dict.fromkeys(ranked))
    found = set(ranked) & gold
    result = {
        "status": "EXACT" if exact else "LOWER_BOUND",
        "any_hit": bool(found),
        "all_hit": gold.issubset(ranked),
        "fraction_recalled": len(found) / len(gold),
    }
    for k in (5, 10, 20):
        hits = len(set(ranked[:k]) & gold)
        dcg = sum(1 / math.log2(i + 2) for i, sid in enumerate(ranked[:k]) if sid in gold)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(gold))))
        result[f"at_{k}"] = (
            {
                "any_hit": bool(hits),
                "all_hit": hits == len(gold),
                "fraction_recalled": hits / len(gold),
                "precision": hits / k,
                "mrr": next((1 / (i + 1) for i, sid in enumerate(ranked[:k]) if sid in gold), 0),
                "ndcg": dcg / ideal,
            }
            if exact
            else None
        )
    return result


def bootstrap(values, samples=2000):
    if not values:
        return None
    rng = random.Random(42)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(samples))
    return [means[int(samples * 0.025)], means[min(samples - 1, int(samples * 0.975))]]
