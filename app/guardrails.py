from __future__ import annotations

from .config import get_settings
from .schemas import CitedClause, ClassifierResult, ConfidenceLevel


def classifier_gate(c: ClassifierResult) -> str | None:
    s = get_settings()
    if c.policy_type == "unknown":
        return "Query is out of scope for the supported policy types (auto/home/health/life)."
    if c.confidence < s.min_classifier_confidence:
        return (
            f"Classifier confidence {c.confidence:.2f} below threshold "
            f"{s.min_classifier_confidence:.2f}; refusing rather than guessing a policy."
        )
    return None


def retrieval_gate(citations: list[CitedClause]) -> str | None:
    s = get_settings()
    if not citations:
        return "No matching clauses found in the indexed policy corpus."
    top = max(c.similarity for c in citations)
    if top < s.min_retrieval_similarity:
        return (
            f"Top retrieval similarity {top:.2f} below threshold "
            f"{s.min_retrieval_similarity:.2f}; insufficient grounding to answer."
        )
    return None


def confidence_from_signals(top_sim: float, classifier_conf: float, verified: bool) -> ConfidenceLevel:
    if not verified:
        return ConfidenceLevel.low
    if top_sim >= 0.55 and classifier_conf >= 0.75:
        return ConfidenceLevel.high
    if top_sim >= 0.40:
        return ConfidenceLevel.medium
    return ConfidenceLevel.low


def verify_citation_in_context(answer_quote: str, citations: list[CitedClause]) -> bool:
    """Rule-based verifier: confirm the model's quoted snippet appears verbatim in
    a retrieved chunk. Cheaper and more deterministic than a second LLM call, and
    sufficient because the generation prompt requires copying clause text exactly.
    """
    if not answer_quote:
        return False
    needle = " ".join(answer_quote.lower().split())
    if len(needle) < 12:
        return False
    for c in citations:
        haystack = " ".join(c.text.lower().split())
        if needle in haystack:
            return True
    return False
