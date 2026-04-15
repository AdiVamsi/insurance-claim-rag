from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

PolicyType = Literal["auto", "home", "health", "life", "unknown"]


class ConfidenceLevel(str, Enum):
    high = "high"
    medium = "medium"
    low = "low"


class ClaimQuery(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    policy_type_hint: PolicyType | None = None


class CitedClause(BaseModel):
    text: str
    source_file: str
    page_number: int
    section_heading: str
    policy_type: PolicyType
    similarity: float = Field(ge=0.0, le=1.0)


class ClassifierResult(BaseModel):
    policy_type: PolicyType
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str


class ClaimAnswer(BaseModel):
    query: str
    answer: str
    decision: Literal["answered", "refused"]
    refusal_reason: str | None = None
    confidence: ConfidenceLevel
    classifier: ClassifierResult
    citations: list[CitedClause] = []
    audit_trail: dict = Field(
        default_factory=dict,
        description="Per-stage decisions intended for adjuster review.",
    )
