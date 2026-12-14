"""Hybrid retrieval: vector search and full-text search merged with reciprocal rank fusion (RRF)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .providers import Embedder
from .store import Hit, VectorStore

Mode = Literal["hybrid", "vector", "keyword"]


@dataclass
class RankedHit:
    chunk_id: int
    source: str
    page: int | None
    chunk_index: int
    content: str
    score: float  # RRF score in hybrid mode, otherwise the single retriever's score
    similarity: float | None = None  # cosine similarity to the question, when vector search ran
    vector_rank: int | None = None  # 1-based rank in vector search
    keyword_rank: int | None = None  # 1-based rank in full-text search
    retrievers: list[str] = field(default_factory=list)


def reciprocal_rank_fusion(vector_hits: list[Hit], keyword_hits: list[Hit], k: int, rrf_k: int = 60) -> list[RankedHit]:
    """score(d) = sum over retrievers of 1 / (rrf_k + rank_d). Ties break on chunk id for determinism."""
    merged: dict[int, RankedHit] = {}
    for rank, hit in enumerate(vector_hits, start=1):
        item = merged.setdefault(hit.chunk_id, _ranked(hit))
        item.vector_rank, item.similarity = rank, hit.score
        item.score += 1.0 / (rrf_k + rank)
        item.retrievers.append("vector")
    for rank, hit in enumerate(keyword_hits, start=1):
        item = merged.setdefault(hit.chunk_id, _ranked(hit))
        item.keyword_rank = rank
        item.score += 1.0 / (rrf_k + rank)
        item.retrievers.append("keyword")
    return sorted(merged.values(), key=lambda h: (-h.score, h.chunk_id))[:k]


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, candidate_k: int = 20, rrf_k: int = 60) -> None:
        self.store = store
        self.embedder = embedder
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def search(self, query: str, k: int, mode: Mode = "hybrid") -> list[RankedHit]:
        if mode == "keyword":
            return [_single(h, "keyword", rank) for rank, h in enumerate(self.store.keyword_search(query, k), 1)]
        vector_hits = self.store.vector_search(self.embedder.embed_query(query), max(k, self.candidate_k))
        if mode == "vector":
            return [_single(h, "vector", rank) for rank, h in enumerate(vector_hits[:k], 1)]
        keyword_hits = self.store.keyword_search(query, max(k, self.candidate_k))
        return reciprocal_rank_fusion(vector_hits, keyword_hits, k, self.rrf_k)


def has_evidence(hits: list[RankedHit], min_similarity: float) -> bool:
    """Enough support to call the LLM: a chunk at least min_similarity close to the question,
    or, when only full-text search ran, any keyword match."""
    if not hits:
        return False
    similarities = [h.similarity for h in hits if h.similarity is not None]
    if similarities:
        return max(similarities) >= min_similarity
    return any(h.keyword_rank is not None for h in hits)


def _ranked(hit: Hit) -> RankedHit:
    return RankedHit(hit.chunk_id, hit.source, hit.page, hit.chunk_index, hit.content, score=0.0)


def _single(hit: Hit, retriever: str, rank: int) -> RankedHit:
    ranked = _ranked(hit)
    ranked.score = hit.score
    ranked.retrievers = [retriever]
    if retriever == "vector":
        ranked.similarity, ranked.vector_rank = hit.score, rank
    else:
        ranked.keyword_rank = rank
    return ranked
