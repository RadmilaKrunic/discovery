"""Hybrid retrieval: BM25 keyword search plus vector search, fused with RRF."""

from __future__ import annotations

from .ollama import Embedder
from .store import Hit, Store

RRF_K = 60  # standard constant from the Reciprocal Rank Fusion paper


def hybrid_search(store: Store, embedder: Embedder, query: str, k: int = 8) -> list[Hit]:
    pool = max(k * 4, 20)
    keyword_ids = store.keyword_search(query, pool)
    vector_ids = store.vector_search(embedder.embed_query(query), pool) if store.has_vectors() else []

    scores: dict[int, float] = {}
    for ranking in (keyword_ids, vector_ids):
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
    best = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k]
    return store.hits(best)
