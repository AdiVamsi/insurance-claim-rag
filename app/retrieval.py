from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from .config import get_settings
from .schemas import CitedClause, PolicyType


@dataclass
class Chunk:
    text: str
    source_file: str
    page_number: int
    section_heading: str
    policy_type: PolicyType


@lru_cache
def _embedder() -> SentenceTransformer:
    return SentenceTransformer(get_settings().embedding_model)


@lru_cache
def _client() -> chromadb.PersistentClient:
    s = get_settings()
    s.chroma_path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(s.chroma_path),
        settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
    )


def _collection():
    s = get_settings()
    return _client().get_or_create_collection(
        name=s.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection() -> None:
    s = get_settings()
    try:
        _client().delete_collection(s.chroma_collection)
    except Exception:  # noqa: BLE001 — collection may not exist on a fresh run
        pass


def _embed(texts: list[str]) -> list[list[float]]:
    vecs = _embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return [v.tolist() for v in vecs]


def index_chunks(chunks: Iterable[Chunk]) -> int:
    chunks = list(chunks)
    if not chunks:
        return 0
    coll = _collection()
    ids = [f"{c.source_file}::p{c.page_number}::{i}" for i, c in enumerate(chunks)]
    metadatas = [
        {
            "source_file": c.source_file,
            "page_number": c.page_number,
            "section_heading": c.section_heading,
            "policy_type": c.policy_type,
        }
        for c in chunks
    ]
    documents = [c.text for c in chunks]
    embeddings = _embed(documents)
    coll.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
    return len(chunks)


def search(
    query: str,
    *,
    policy_type: PolicyType | None = None,
    k: int | None = None,
) -> list[CitedClause]:
    s = get_settings()
    k = k or s.top_k
    coll = _collection()
    if coll.count() == 0:
        return []

    where = None
    if policy_type and policy_type != "unknown":
        where = {"policy_type": policy_type}

    qvec = _embed([query])[0]
    res = coll.query(
        query_embeddings=[qvec],
        n_results=k,
        where=where,
    )
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    out: list[CitedClause] = []
    for doc, meta, dist in zip(docs, metas, dists):
        # Chroma cosine distance ∈ [0, 2]; similarity = 1 - distance, clamped.
        sim = max(0.0, min(1.0, 1.0 - float(dist)))
        out.append(
            CitedClause(
                text=doc,
                source_file=meta["source_file"],
                page_number=int(meta["page_number"]),
                section_heading=meta["section_heading"],
                policy_type=meta["policy_type"],
                similarity=sim,
            )
        )
    return out
