from app.guardrails import (
    classifier_gate,
    confidence_from_signals,
    retrieval_gate,
    verify_citation_in_context,
)
from app.schemas import CitedClause, ClassifierResult, ConfidenceLevel


def _clause(text: str, sim: float = 0.7) -> CitedClause:
    return CitedClause(
        text=text,
        source_file="x.pdf",
        page_number=1,
        section_heading="1. X",
        policy_type="auto",
        similarity=sim,
    )


def test_classifier_gate_refuses_unknown():
    c = ClassifierResult(policy_type="unknown", confidence=0.99, rationale="")
    assert classifier_gate(c) is not None


def test_classifier_gate_refuses_low_confidence():
    c = ClassifierResult(policy_type="auto", confidence=0.10, rationale="")
    assert classifier_gate(c) is not None


def test_classifier_gate_passes_high_confidence():
    c = ClassifierResult(policy_type="auto", confidence=0.9, rationale="")
    assert classifier_gate(c) is None


def test_retrieval_gate_refuses_empty():
    assert retrieval_gate([]) is not None


def test_retrieval_gate_refuses_low_similarity():
    assert retrieval_gate([_clause("foo", sim=0.05)]) is not None


def test_retrieval_gate_passes_strong_match():
    assert retrieval_gate([_clause("foo", sim=0.7)]) is None


def test_verify_citation_matches_substring():
    c = _clause("Comprehensive coverage pays for direct and accidental loss to your covered auto.")
    assert verify_citation_in_context("pays for direct and accidental loss", [c])


def test_verify_citation_rejects_fabricated_quote():
    c = _clause("Comprehensive coverage pays for direct and accidental loss.")
    assert not verify_citation_in_context("we cover unicorns and dragons absolutely", [c])


def test_verify_citation_rejects_too_short_quote():
    c = _clause("anything")
    assert not verify_citation_in_context("hi", [c])


def test_confidence_signals():
    assert confidence_from_signals(0.9, 0.9, True) == ConfidenceLevel.high
    assert confidence_from_signals(0.45, 0.9, True) == ConfidenceLevel.medium
    assert confidence_from_signals(0.9, 0.9, False) == ConfidenceLevel.low
    assert confidence_from_signals(0.1, 0.9, True) == ConfidenceLevel.low
