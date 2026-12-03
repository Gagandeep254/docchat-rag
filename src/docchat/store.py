"""Qdrant vector store with a dense and a sparse (BM25) vector per chunk.

Runs against a Qdrant server (``DOCCHAT_QDRANT_URL``, e.g. docker compose) or
in embedded on-disk mode with no server at all — same code either way.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from qdrant_client import QdrantClient, models

from docchat.models import Chunk

log = logging.getLogger(__name__)

DENSE = "dense"
SPARSE = "bm25"


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int):
        self.client = client
        self.collection = collection
        self.dim = dim
        self.ensure_collection()

    @classmethod
    def connect(cls, *, url: str | None, path: Path | None, collection: str, dim: int,
                api_key: str | None = None) -> VectorStore:
        if url:
            client = QdrantClient(url=url, api_key=api_key)
        elif path is None:
            client = _Locked(QdrantClient(location=":memory:"))
        else:
            path.mkdir(parents=True, exist_ok=True)
            client = _Locked(QdrantClient(path=str(path)))
        return cls(client, collection, dim)

    # ------------------------------------------------------------------ schema

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            vectors = info.config.params.vectors
            size = vectors[DENSE].size if isinstance(vectors, dict) else None
            if size is not None and size != self.dim:
                raise RuntimeError(
                    f"Collection '{self.collection}' has {size}-d vectors but the embedder "
                    f"produces {self.dim}-d. Use another DOCCHAT_COLLECTION or run "
                    "`docchat reset`.")
            return
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: models.VectorParams(size=self.dim,
                                                       distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(
                modifier=models.Modifier.IDF)},
        )
        if isinstance(self.client, _Locked):
            return  # embedded mode has no payload indexes
        for field in ("doc_id", "source"):
            self.client.create_payload_index(self.collection, field,
                                             models.PayloadSchemaType.KEYWORD)

    def reset(self) -> None:
        if isinstance(self.client, _Locked):
            # Embedded mode: deleting the collection folder fails silently on
            # Windows while its storage file is open, and the old points come
            # back. Deleting the points themselves is reliable everywhere.
            self.client.delete(self.collection, wait=True,
                               points_selector=models.FilterSelector(filter=models.Filter()))
            return
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.ensure_collection()

    # ------------------------------------------------------------------ writes

    def upsert(self, chunks: list[Chunk], dense: list[list[float]],
               sparse: list[tuple[list[int], list[float]]], content_hash: str = "",
               batch_size: int = 128) -> None:
        points = [
            models.PointStruct(
                id=c.id,
                vector={DENSE: d, SPARSE: models.SparseVector(indices=s[0], values=s[1])},
                payload={**c.payload(), "content_hash": content_hash},
            )
            for c, d, s in zip(chunks, dense, sparse, strict=True)
        ]
        for i in range(0, len(points), batch_size):
            self.client.upsert(self.collection, points=points[i:i + batch_size], wait=True)

    def delete_document(self, doc_id: str) -> None:
        self.client.delete(self.collection, points_selector=models.FilterSelector(
            filter=_match("doc_id", doc_id)), wait=True)

    # ------------------------------------------------------------------ reads

    def document_hash(self, doc_id: str) -> str | None:
        points, _ = self.client.scroll(self.collection, scroll_filter=_match("doc_id", doc_id),
                                       limit=1, with_payload=["content_hash"])
        return points[0].payload.get("content_hash") if points else None

    def search_dense(self, vector: list[float], limit: int,
                     sources: list[str] | None = None) -> list[tuple[Chunk, float]]:
        res = self.client.query_points(self.collection, query=vector, using=DENSE, limit=limit,
                                       query_filter=_sources(sources), with_payload=True)
        return [(Chunk.from_payload(p.payload), p.score) for p in res.points]

    def search_sparse(self, indices: list[int], values: list[float], limit: int,
                      sources: list[str] | None = None) -> list[tuple[Chunk, float]]:
        if not indices:
            return []
        res = self.client.query_points(
            self.collection, query=models.SparseVector(indices=indices, values=values),
            using=SPARSE, limit=limit, query_filter=_sources(sources), with_payload=True)
        return [(Chunk.from_payload(p.payload), p.score) for p in res.points]

    def list_documents(self) -> list[dict]:
        docs: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=256, offset=offset,
                with_payload=["doc_id", "source", "title", "page", "content_hash"])
            for p in points:
                d = docs.setdefault(p.payload["doc_id"], {
                    "doc_id": p.payload["doc_id"], "source": p.payload["source"],
                    "title": p.payload["title"], "chunks": 0, "pages": set(),
                    "content_hash": p.payload.get("content_hash", "")})
                d["chunks"] += 1
                if p.payload.get("page") is not None:
                    d["pages"].add(p.payload["page"])
            if offset is None:
                break
        out = []
        for d in docs.values():
            d["pages"] = len(d["pages"]) or None
            out.append(d)
        return sorted(out, key=lambda d: d["source"])

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count


class _Locked:
    """Serialise calls to an embedded (in-process) Qdrant, which is not thread-safe.

    The API serves requests from a thread pool; a Qdrant server handles its own
    concurrency, so this wrapper is only used in embedded mode.
    """

    def __init__(self, client: QdrantClient):
        self._client = client
        self._lock = threading.RLock()

    def __getattr__(self, name: str):
        attr = getattr(self._client, name)
        if not callable(attr):
            return attr

        def locked(*args, **kwargs):
            with self._lock:
                return attr(*args, **kwargs)

        return locked


def _match(field: str, value: str) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key=field,
                                                     match=models.MatchValue(value=value))])


def _sources(sources: list[str] | None) -> models.Filter | None:
    if not sources:
        return None
    return models.Filter(must=[models.FieldCondition(key="source",
                                                     match=models.MatchAny(any=sources))])
