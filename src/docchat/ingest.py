"""Ingestion pipeline: load -> chunk -> embed (dense + sparse) -> upsert.

Idempotent: a document is keyed by its file name and skipped when its
content hash is unchanged. A changed document has its old chunks deleted
first, so stale chunks never linger in the index.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from docchat.chunking import chunk_document, doc_id_for
from docchat.config import Settings
from docchat.embeddings import Embedder, SparseEncoder
from docchat.models import LoadedDocument
from docchat.store import VectorStore

log = logging.getLogger(__name__)


@dataclass
class IngestResult:
    source: str
    doc_id: str
    status: str  # "indexed" | "updated" | "unchanged" | "empty"
    chunks: int = 0
    seconds: float = 0.0


class Ingestor:
    def __init__(self, settings: Settings, store: VectorStore, embedder: Embedder,
                 sparse: SparseEncoder):
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.sparse = sparse

    def ingest(self, doc: LoadedDocument, force: bool = False) -> IngestResult:
        started = time.perf_counter()
        doc_id = doc_id_for(doc.source)
        existing = self.store.document_hash(doc_id)
        if existing == doc.content_hash and not force:
            return IngestResult(doc.source, doc_id, "unchanged")

        chunks = chunk_document(doc, self.settings.chunk_size, self.settings.chunk_overlap)
        if existing is not None:
            self.store.delete_document(doc_id)
        if not chunks:
            return IngestResult(doc.source, doc_id, "empty")

        texts = [c.embedding_text() for c in chunks]
        dense = self.embedder.embed_documents(texts)
        sparse = self.sparse.encode_documents(texts)
        self.store.upsert(chunks, dense, sparse, content_hash=doc.content_hash)
        result = IngestResult(doc.source, doc_id, "updated" if existing else "indexed",
                              len(chunks), round(time.perf_counter() - started, 3))
        log.info("%s: %s (%d chunks, %.2fs)", doc.source, result.status, result.chunks,
                 result.seconds)
        return result
