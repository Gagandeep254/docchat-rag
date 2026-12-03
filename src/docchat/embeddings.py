"""Dense embeddings, sparse (BM25) vectors and cross-encoder reranking.

Production uses FastEmbed (ONNX models that run on CPU, no GPU or API key).
The ``Hash*`` implementations are tiny, deterministic stand-ins used by the
test suite and CI so the whole pipeline runs offline in milliseconds.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from functools import lru_cache
from typing import Protocol

from docchat.config import Settings

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i in is it its of on or "
    "our the their this to was what when where which who why will with you your".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SparseEncoder(Protocol):
    name: str

    def encode_documents(self, texts: list[str]) -> list[tuple[list[int], list[float]]]: ...

    def encode_query(self, text: str) -> tuple[list[int], list[float]]: ...


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


# --------------------------------------------------------------------------- FastEmbed


class FastEmbedEmbedder:
    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self.name = model_name
        self._model = TextEmbedding(model_name)
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts, batch_size=32)]

    def embed_query(self, text: str) -> list[float]:
        # query_embed applies the model's query instruction (e.g. for BGE).
        return next(iter(self._model.query_embed(text))).tolist()


class FastEmbedSparse:
    """BM25 term weights; Qdrant applies IDF at query time (Modifier.IDF)."""

    def __init__(self, model_name: str):
        from fastembed import SparseTextEmbedding

        self.name = model_name
        self._model = SparseTextEmbedding(model_name)

    def encode_documents(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [(e.indices.tolist(), e.values.tolist()) for e in self._model.embed(texts)]

    def encode_query(self, text: str) -> tuple[list[int], list[float]]:
        e = next(iter(self._model.query_embed(text)))
        return e.indices.tolist(), e.values.tolist()


class FastEmbedReranker:
    def __init__(self, model_name: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model_name
        self._model = TextCrossEncoder(model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, texts)]


# --------------------------------------------------------------------------- offline stand-ins


def _bucket(token: str, size: int) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big") % size


class HashEmbedder:
    """Hashed bag of words + character trigrams. Deterministic, no downloads."""

    name = "hash-embedder"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        tokens = tokenize(text)
        for tok in tokens:
            v[_bucket(tok, self.dim)] += 1.0
            padded = f"#{tok}#"
            for i in range(len(padded) - 2):
                v[_bucket(padded[i:i + 3], self.dim)] += 0.3
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class HashSparse:
    name = "hash-bm25"
    SPACE = 2**31 - 1

    def _encode(self, text: str, saturate: bool) -> tuple[list[int], list[float]]:
        counts = Counter(_bucket(t, self.SPACE) for t in tokenize(text))
        k1 = 1.2
        items = sorted(counts.items())
        if saturate:
            return [i for i, _ in items], [c * (k1 + 1) / (c + k1) for _, c in items]
        return [i for i, _ in items], [1.0 for _ in items]

    def encode_documents(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [self._encode(t, saturate=True) for t in texts]

    def encode_query(self, text: str) -> tuple[list[int], list[float]]:
        return self._encode(text, saturate=False)


class OverlapReranker:
    """Fraction of query terms present in the passage (a crude cross-encoder)."""

    name = "overlap-reranker"

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(tokenize(query))
        if not q:
            return [0.0] * len(texts)
        return [len(q & set(tokenize(t))) / len(q) for t in texts]


# --------------------------------------------------------------------------- factories


@lru_cache(maxsize=4)
def _cached(kind: str, model_name: str):
    return {"dense": FastEmbedEmbedder, "sparse": FastEmbedSparse,
            "rerank": FastEmbedReranker}[kind](model_name)


def make_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "hash":
        return HashEmbedder()
    return _cached("dense", settings.embedding_model)


def make_sparse(settings: Settings) -> SparseEncoder:
    if settings.embedder == "hash":
        return HashSparse()
    return _cached("sparse", settings.sparse_model)


def make_reranker(settings: Settings) -> Reranker:
    if settings.embedder == "hash":
        return OverlapReranker()
    return _cached("rerank", settings.rerank_model)
