"""LongMemEval_S evaluation using Engram's isolated native lifecycle."""

SCHEMA_VERSION = 1
METHODS = ("native", "bm25", "vector", "hybrid", "kg", "hybrid_kg")
SCORE_LABEL = "LongMemEval accuracy with configured Frontier judge"
OFFICIAL_SCORE_LABEL = "LongMemEval accuracy with official GPT-4o judge"


def evaluation_methods(profile):
    return ("native",) if profile == "focused" else METHODS
