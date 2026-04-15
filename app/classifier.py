from .llm import chat_json
from .schemas import ClassifierResult, PolicyType

_SYSTEM = """You are a routing classifier for an insurance claims assistant.
Classify the user query into exactly one of: auto, home, health, life, unknown.

Rules:
- Pick "unknown" for greetings, off-topic questions, or queries that don't map to a
  specific personal-lines insurance product (auto / home / health / life).
- Confidence must reflect ambiguity. A clearly off-topic query gets unknown @ 0.95+.
  A query that could plausibly fit two products gets the better fit at <= 0.6.
- Respond with JSON: {"policy_type": str, "confidence": float, "rationale": str}.
"""

_VALID: set[PolicyType] = {"auto", "home", "health", "life", "unknown"}


def classify(query: str) -> ClassifierResult:
    raw = chat_json(_SYSTEM, query)
    pt = raw.get("policy_type", "unknown")
    if pt not in _VALID:
        pt = "unknown"
    conf = float(raw.get("confidence", 0.0))
    conf = max(0.0, min(1.0, conf))
    return ClassifierResult(
        policy_type=pt,  # type: ignore[arg-type]
        confidence=conf,
        rationale=str(raw.get("rationale", ""))[:500],
    )
