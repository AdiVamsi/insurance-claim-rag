# insurance-claims-rag

A grounded retrieval service for insurance claim adjudication. Every answer is
backed by a verbatim policy clause and a JSON audit trail an adjuster can hand
to compliance. When the corpus doesn't support an answer, the service refuses
instead of guessing.

This is not a chatbot. The output is structured JSON — decision, cited clause
with page and section, classifier rationale, confidence band — designed to drop
into a downstream review queue.

## What it does

```
              POST /ask                                     ClaimAnswer JSON
                  │                                                ▲
                  ▼                                                │
   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌─────────┐
   │ classify │──▶│ retrieve │──▶│  ground  │──▶│  verify  │──▶│ format  │
   └────┬─────┘   └────┬─────┘   └────┬─────┘   └────┬─────┘   └─────────┘
        │              │              │              │
        ▼ low conf     ▼ low sim      │              ▼ quote not in context
        └────────────────────────────refuse──────────┘

   Ingest:   PDFs ─▶ pypdf per page ─▶ heading-aware split ─▶ MiniLM ─▶ ChromaDB
                                                                       (filtered
                                                                        by policy_type)
```

Each request runs through a LangGraph state machine with three independent
gates: classifier confidence, top retrieval similarity, and a verifier that
confirms the model's quoted snippet appears in the retrieved context. Any gate
can refuse; the gate that tripped is recorded in `audit_trail`.

## Quickstart

Requires Python 3.11+. ~2 minutes from clone to first response.

```bash
git clone <this-repo> insurance-claims-rag
cd insurance-claims-rag

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env        # paste your OPENAI_API_KEY
./scripts/ingest.sh          # generates synthetic PDFs if missing, then indexes

uvicorn app.main:app --reload
```

Then:

```bash
curl -s http://127.0.0.1:8000/health
# {"status":"ok","version":"0.1.0"}

curl -s -X POST http://127.0.0.1:8000/ask \
  -H 'content-type: application/json' \
  -d '{"query": "Does my auto comprehensive coverage pay for flood damage?"}' | jq
```

## Example response

Answered query:

```json
{
  "query": "Does my auto comprehensive coverage pay for flood damage?",
  "answer": "Flood damage is included only if specifically endorsed; absent that endorsement, flood loss is not covered under comprehensive.",
  "decision": "answered",
  "refusal_reason": null,
  "confidence": "high",
  "classifier": {
    "policy_type": "auto",
    "confidence": 0.95,
    "rationale": "Mentions auto and comprehensive coverage."
  },
  "citations": [
    {
      "text": "Comprehensive coverage pays for direct and accidental loss to your covered auto from perils other than collision, including fire, theft, vandalism, falling objects, hail, and impact with an animal. Flood damage is included only if specifically endorsed; absent that endorsement, flood loss is not covered under this section.",
      "source_file": "auto_personal_policy.pdf",
      "page_number": 1,
      "section_heading": "3. Comprehensive Coverage",
      "policy_type": "auto",
      "similarity": 0.71
    }
  ],
  "audit_trail": {
    "classify": {"policy_type": "auto", "confidence": 0.95, "rationale": "..."},
    "retrieve": {"k": 5, "top_sim": 0.71},
    "ground":   {"cited_index": 0, "sufficient": true},
    "verify":   {"verified": true, "quote_len": 89}
  }
}
```

Refusal (out-of-scope):

```json
{
  "query": "What's the weather like in San Francisco today?",
  "answer": "I can't answer this from the indexed policy corpus.",
  "decision": "refused",
  "refusal_reason": "Query is out of scope for the supported policy types (auto/home/health/life).",
  "confidence": "low",
  "classifier": {"policy_type": "unknown", "confidence": 0.99, "rationale": "..."},
  "citations": [],
  "audit_trail": {"classify": {"policy_type": "unknown", "confidence": 0.99}}
}
```

## API

| Method | Path        | Body            | Returns          |
|--------|-------------|-----------------|------------------|
| GET    | `/health`   | —               | `{status, version}` |
| POST   | `/classify` | `ClaimQuery`    | `ClassifierResult` (debug) |
| POST   | `/ask`      | `ClaimQuery`    | `ClaimAnswer` |

Schemas in `app/schemas.py`. `ClaimQuery` accepts an optional `policy_type_hint`
that bypasses the classifier — useful when the caller already knows the line of
business from claim metadata.

## Eval

The harness in `tests/test_eval.py` runs 21 gold Q&A pairs (19 in-scope + 2
out-of-scope) and checks retrieval and refusal behavior without calling the
LLM, so it's reproducible on a fresh clone.

```
./scripts/eval.sh
```

Latest run on the synthetic corpus:

| Metric | Value | N |
|---|---|---|
| Retrieval hit@1 | 84% | 19 |
| Retrieval hit@3 | 95% | 19 |
| Refusal precision (out-of-scope) | 100% | 2 |
| Citation policy-type consistency | 95% | 19 |

Per-question results are written to `data/eval/last_run.md`. The test asserts
hard floors on hit@3 and refusal precision so silent regressions break the
build.

## Configuration

All thresholds are env vars (see `.env.example`). The two that matter:

- `MIN_RETRIEVAL_SIMILARITY` (default 0.30) — top retrieved chunk must beat
  this or the request refuses. Tuned so off-topic queries fall below it on this
  corpus; raise it for higher precision, lower for higher recall.
- `MIN_CLASSIFIER_CONFIDENCE` (default 0.55) — below this the classifier
  refuses rather than route to a possibly-wrong policy section.

To run against a local OpenAI-compatible server (Ollama, vLLM), set
`OPENAI_BASE_URL` and `OPENAI_MODEL`.

## What's intentionally out of scope

- **No hosting.** No Dockerfile, no CI, no Vercel/Render/Fly config. Local-only
  by design — this is a portfolio reference, not a deploy target.
- **No frontend.** REST + CLI + eval. A UI would obscure what the system
  actually returns.
- **No auth, rate limiting, or observability stack.** Add via reverse proxy in
  any real deployment.
- **No reranker.** At ~36 chunks across 5 PDFs, MiniLM + the policy-type
  filter already hits 95% top-3. A cross-encoder would be ceremony at this
  size.
- **No fine-tuning.** The grounding prompt + verifier do the work that a tuned
  model would, and stay debuggable.
- **No conversational memory.** Each `/ask` is independent — adjudication is a
  per-claim decision, not a chat.

See `docs/architecture.md` for the decisions log behind these choices.

## Project layout

```
app/                 FastAPI service + LangGraph workflow + retrieval
  main.py            REST endpoints
  graph.py           classify → retrieve → ground → verify → format
  retrieval.py       Chroma wrapper, heading-aware indexing
  classifier.py      LLM router (auto/home/health/life/unknown)
  guardrails.py      classifier + retrieval gates, verifier, confidence bands
  ingest.py          CLI to chunk + embed + persist
data/
  policies/          5 synthetic, watermarked policy PDFs
  eval/gold_qa.jsonl 21 gold Q&A pairs
tests/               retrieval, guardrails, eval harness
docs/architecture.md Mermaid diagrams + decisions log
```

## License

MIT.
