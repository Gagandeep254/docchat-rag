"""Hybrid retrieval: dense + BM25 -> Reciprocal Rank Fusion -> cross-encoder rerank.

* dense   — semantic similarity; good at paraphrases ("cancel" ~ "terminate").
* sparse  — BM25 keyword match; good at exact terms, codes and names ("ERR-429").
* hybrid  — fuse both rankings with RRF: score = sum(1 / (k + rank)).
* hybrid_rerank — re-score the fused candidates with a cross-encoder that reads
  query and passage together (slower, most accurate).

Every mode is selectable at query time so the evaluation harness can compare them.
"""

from __future__ import annotations

from collections.abc import Callable

from docchat.config import RetrievalMode, Settings
from docchat.embeddings import Embedder, Reranker, SparseEncoder
from docchat.models import Chunk, RetrievedChunk
from docchat.store import VectorStore


def rrf_fuse(rankings: dict[str, list[Chunk]], k: int = 60) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion of several ranked lists (1-based ranks)."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, ranked in rankings.items():
        for rank, chunk in enumerate(ranked, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
            chunks[chunk.id] = chunk
            ranks.setdefault(chunk.id, {})[name] = rank
    fused = [
        RetrievedChunk(chunks[cid], score, dense_rank=ranks[cid].get("dense"),
                       sparse_rank=ranks[cid].get("sparse"))
        for cid, score in scores.items()
    ]
    return sorted(fused, key=lambda r: r.score, reverse=True)


class Retriever:
    def __init__(self, settings: Settings, store: VectorStore, embedder: Embedder,
                 sparse: SparseEncoder, reranker: Callable[[], Reranker] | None = None):
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.sparse = sparse
        self._reranker_factory = reranker  # loaded lazily: the model is only needed
        self._reranker: Reranker | None = None  # for the hybrid_rerank mode

    @property
    def reranker(self) -> Reranker | None:
        if self._reranker is None and self._reranker_factory is not None:
            self._reranker = self._reranker_factory()
        return self._reranker

    def _dense(self, query: str, n: int, sources: list[str] | None) -> list[Chunk]:
        return [c for c, _ in self.store.search_dense(self.embedder.embed_query(query), n,
                                                       sources)]

    def _sparse(self, query: str, n: int, sources: list[str] | None) -> list[Chunk]:
        indices, values = self.sparse.encode_query(query)
        return [c for c, _ in self.store.search_sparse(indices, values, n, sources)]

    def retrieve(self, query: str, top_k: int | None = None, mode: RetrievalMode | None = None,
                 sources: list[str] | None = None) -> list[RetrievedChunk]:
        top_k = top_k or self.settings.top_k
        mode = mode or self.settings.retrieval_mode
        n = max(self.settings.candidate_k, top_k)

        if mode == "dense":
            hits = self.store.search_dense(self.embedder.embed_query(query), top_k, sources)
            return [RetrievedChunk(c, s, dense_rank=i)
                    for i, (c, s) in enumerate(hits, start=1)]
        if mode == "sparse":
            indices, values = self.sparse.encode_query(query)
            hits = self.store.search_sparse(indices, values, top_k, sources)
            return [RetrievedChunk(c, s, sparse_rank=i)
                    for i, (c, s) in enumerate(hits, start=1)]

        fused = rrf_fuse({"dense": self._dense(query, n, sources),
                          "sparse": self._sparse(query, n, sources)}, k=self.settings.rrf_k)
        if mode == "hybrid" or not fused:
            return fused[:top_k]
        reranker = self.reranker
        if reranker is None:
            raise ValueError("retrieval mode 'hybrid_rerank' needs a reranker")

        candidates = fused[:max(self.settings.rerank_candidates, top_k)]
        scores = reranker.score(query, [r.chunk.embedding_text() for r in candidates])
        for r, s in zip(candidates, scores, strict=True):
            r.rerank_score = s
            r.score = s
        candidates.sort(key=lambda r: r.score, reverse=True)
        # Context pruning: drop passages the cross-encoder judges irrelevant, so they
        # cannot distract the LLM. The best passage is always kept; whether it is good
        # enough to answer from is decided by the chat engine's relevance gate.
        floor = self.settings.min_rerank_score
        if floor is not None:
            candidates = candidates[:1] + [r for r in candidates[1:] if r.score >= floor]
        return candidates[:top_k]
