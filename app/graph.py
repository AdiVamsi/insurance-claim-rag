from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, StateGraph

from . import guardrails, retrieval
from .classifier import classify
from .llm import chat_json
from .schemas import (
    CitedClause,
    ClaimAnswer,
    ClassifierResult,
    ConfidenceLevel,
    PolicyType,
)


class GraphState(TypedDict, total=False):
    query: str
    hint: PolicyType | None
    classifier: ClassifierResult
    citations: list[CitedClause]
    grounded: dict
    verified: bool
    answer: ClaimAnswer
    refusal_reason: str
    audit: dict


_GROUND_SYSTEM = """You are an insurance claims adjuster assistant.
Answer ONLY using the provided clauses. Do not use outside knowledge.

Output JSON: {
  "answer": "<plain-language answer for the adjuster>",
  "cited_index": <0-based index into the provided clauses array>,
  "quote": "<verbatim substring from that clause supporting the answer, 12-300 chars>",
  "sufficient": <true|false>
}

If the clauses do not contain enough information to answer, set sufficient=false
and explain in 'answer' what is missing. Never invent clause text.
"""


def _node_classify(state: GraphState) -> GraphState:
    if state.get("hint") and state["hint"] != "unknown":
        c = ClassifierResult(policy_type=state["hint"], confidence=1.0, rationale="caller-provided hint")
    else:
        c = classify(state["query"])
    audit = state.get("audit", {})
    audit["classify"] = c.model_dump()
    return {**state, "classifier": c, "audit": audit}


def _node_gate_classifier(state: GraphState) -> GraphState:
    reason = guardrails.classifier_gate(state["classifier"])
    if reason:
        return {**state, "refusal_reason": reason}
    return state


def _node_retrieve(state: GraphState) -> GraphState:
    cits = retrieval.search(state["query"], policy_type=state["classifier"].policy_type)
    audit = state.get("audit", {})
    audit["retrieve"] = {
        "k": len(cits),
        "top_sim": max((c.similarity for c in cits), default=0.0),
    }
    return {**state, "citations": cits, "audit": audit}


def _node_gate_retrieval(state: GraphState) -> GraphState:
    reason = guardrails.retrieval_gate(state["citations"])
    if reason:
        return {**state, "refusal_reason": reason}
    return state


def _node_ground(state: GraphState) -> GraphState:
    cits = state["citations"]
    clauses_block = "\n\n".join(
        f"[{i}] (source={c.source_file}, page={c.page_number}, section={c.section_heading})\n{c.text}"
        for i, c in enumerate(cits)
    )
    user = f"QUESTION:\n{state['query']}\n\nCLAUSES:\n{clauses_block}"
    grounded = chat_json(_GROUND_SYSTEM, user)
    audit = state.get("audit", {})
    audit["ground"] = {k: grounded.get(k) for k in ("cited_index", "sufficient")}
    return {**state, "grounded": grounded, "audit": audit}


def _node_verify(state: GraphState) -> GraphState:
    g = state["grounded"]
    cits = state["citations"]
    if not g.get("sufficient", False):
        return {**state, "verified": False, "refusal_reason": g.get("answer", "Insufficient evidence in retrieved clauses.")}
    quote = str(g.get("quote", ""))
    verified = guardrails.verify_citation_in_context(quote, cits)
    audit = state.get("audit", {})
    audit["verify"] = {"verified": verified, "quote_len": len(quote)}
    if not verified:
        return {
            **state,
            "verified": False,
            "refusal_reason": "Verifier could not match the model's quoted clause to retrieval context.",
            "audit": audit,
        }
    return {**state, "verified": True, "audit": audit}


def _node_format(state: GraphState) -> GraphState:
    g = state["grounded"]
    cits = state["citations"]
    idx = int(g.get("cited_index", 0))
    idx = max(0, min(len(cits) - 1, idx))
    top_sim = max(c.similarity for c in cits)
    conf = guardrails.confidence_from_signals(top_sim, state["classifier"].confidence, state["verified"])
    answer = ClaimAnswer(
        query=state["query"],
        answer=str(g.get("answer", "")),
        decision="answered",
        confidence=conf,
        classifier=state["classifier"],
        citations=[cits[idx]],
        audit_trail=state.get("audit", {}),
    )
    return {**state, "answer": answer}


def _node_refuse(state: GraphState) -> GraphState:
    classifier = state.get("classifier") or ClassifierResult(
        policy_type="unknown", confidence=0.0, rationale="not run"
    )
    answer = ClaimAnswer(
        query=state["query"],
        answer="I can't answer this from the indexed policy corpus.",
        decision="refused",
        refusal_reason=state.get("refusal_reason", "guardrail tripped"),
        confidence=ConfidenceLevel.low,
        classifier=classifier,
        citations=state.get("citations", [])[:1],
        audit_trail=state.get("audit", {}),
    )
    return {**state, "answer": answer}


def _route_after_classify(state: GraphState) -> str:
    return "refuse" if state.get("refusal_reason") else "retrieve"


def _route_after_retrieve(state: GraphState) -> str:
    return "refuse" if state.get("refusal_reason") else "ground"


def _route_after_verify(state: GraphState) -> str:
    return "refuse" if state.get("refusal_reason") else "format"


def build_graph():
    g = StateGraph(GraphState)
    g.add_node("classify", _node_classify)
    g.add_node("gate_classifier", _node_gate_classifier)
    g.add_node("retrieve", _node_retrieve)
    g.add_node("gate_retrieval", _node_gate_retrieval)
    g.add_node("ground", _node_ground)
    g.add_node("verify", _node_verify)
    g.add_node("format", _node_format)
    g.add_node("refuse", _node_refuse)

    g.set_entry_point("classify")
    g.add_edge("classify", "gate_classifier")
    g.add_conditional_edges("gate_classifier", _route_after_classify, {"refuse": "refuse", "retrieve": "retrieve"})
    g.add_edge("retrieve", "gate_retrieval")
    g.add_conditional_edges("gate_retrieval", _route_after_retrieve, {"refuse": "refuse", "ground": "ground"})
    g.add_edge("ground", "verify")
    g.add_conditional_edges("verify", _route_after_verify, {"refuse": "refuse", "format": "format"})
    g.add_edge("format", END)
    g.add_edge("refuse", END)
    return g.compile()


_compiled = None


def run(query: str, hint: PolicyType | None = None) -> ClaimAnswer:
    global _compiled
    if _compiled is None:
        _compiled = build_graph()
    final = _compiled.invoke({"query": query, "hint": hint, "audit": {}})
    return final["answer"]
