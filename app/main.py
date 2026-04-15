from fastapi import FastAPI

from . import __version__
from .classifier import classify
from .graph import run as run_graph
from .schemas import ClaimAnswer, ClaimQuery, ClassifierResult

app = FastAPI(
    title="Insurance Claims RAG",
    version=__version__,
    description="Grounded claim adjudication assistant. Every answer ships with cited clauses and an audit trail.",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/ask", response_model=ClaimAnswer)
def ask(q: ClaimQuery) -> ClaimAnswer:
    return run_graph(q.query, hint=q.policy_type_hint)


@app.post("/classify", response_model=ClassifierResult)
def classify_endpoint(q: ClaimQuery) -> ClassifierResult:
    return classify(q.query)
