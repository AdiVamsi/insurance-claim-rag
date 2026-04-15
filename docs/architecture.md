# Architecture

## Query graph

```mermaid
flowchart LR
    Q[POST /ask] --> C[classify]
    C --> GC{classifier gate}
    GC -- pass --> R[retrieve]
    GC -- fail --> X[refuse]
    R --> GR{retrieval gate}
    GR -- pass --> G[ground]
    GR -- fail --> X
    G --> V[verify]
    V -- mismatch --> X
    V -- match --> F[format]
    F --> A[ClaimAnswer JSON]
    X --> A
```

The same gates run on every request. There is no path that produces an answer
without (1) a confident policy-type classification, (2) a retrieved clause above
the similarity threshold, and (3) a verifier match between the model's quoted
text and the retrieval context. Anything else returns a refusal with the
specific gate that tripped recorded in `audit_trail`.

## Ingest path

```mermaid
flowchart LR
    P[PDFs in data/policies] --> PR[pypdf per-page extract]
    PR --> S[heading-based clause split]
    S --> RS[recursive sentence split if > 1200 chars]
    RS --> E[sentence-transformers MiniLM embed]
    E --> Ch[ChromaDB persistent collection]
```

Chunks carry `policy_type`, `section_heading`, `page_number`, and `source_file`
into Chroma metadata. The retriever filters on `policy_type` so a
classified-as-auto query never sees life-insurance clauses, even if the cosine
similarity would otherwise compete.

## Decisions log

### Heading-aware chunking, not fixed window
Adjusters cite by clause ("Section 3 Comprehensive"), not by token offset. A
fixed-size window cuts clauses in half and produces citations that look correct
but read unprofessionally on handoff. The heading regex covers the formats the
synthetic corpus uses; a real policy library would extend it. The recursive
fallback caps chunk size so MiniLM's 256-token window isn't exceeded silently.

### Pre-retrieval classification (LLM router)
A query like "what's my deductible" is ambiguous across all four policy types.
Filtering Chroma by classified `policy_type` raises retrieval precision more
cheaply than re-ranking, and the classifier's confidence becomes a first-class
refusal signal. Cost is ~50 input tokens per request.

### Rule-based verifier, not a second LLM call
The grounding prompt requires the model to copy a 12-300 char verbatim quote
from the cited clause. The verifier checks that quote appears in the retrieval
context (whitespace-normalized substring match). This catches the failure mode
we actually care about — the model paraphrasing a clause that doesn't exist —
deterministically and for free. A second LLM call would add latency and a new
failure surface (the verifier itself hallucinating).

### Three confidence levels, not a numeric score
Adjusters route by confidence band ("auto-approve", "review", "decline"). A
calibrated 0–1 score implies precision the system doesn't have. The bands are
derived from top retrieval similarity × classifier confidence × verifier
outcome.

### Eval harness skips the LLM
The metrics that catch silent regressions — retrieval hit@k, refusal precision —
don't require generation. Keeping `pytest` runnable on a fresh clone with no
API key was worth more than testing answer quality, which is checked by hand
against the gold set.

### No reranker
At this corpus size (~30 chunks across 5 PDFs), MiniLM + policy-type filter
already hits 100% top-3 on the gold set. A cross-encoder reranker would be
sensible at 10k+ chunks; here it would be ceremony.

### Synthetic corpus, watermarked
Real policy text is copyrighted and varies wildly by carrier. Synthetic clauses
keep the demo legally clean, let the gold set assert exact section headings,
and visibly mark every page so a reader doesn't mistake them for real product.
