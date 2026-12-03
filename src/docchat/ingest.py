"""Ingestion pipeline: load -> chunk -> embed (dense + sparse) -> upsert.

Idempotent: a document is keyed by its file name and skipped when neither
its content nor the indexing configuration (chunker version, chunk size and
overlap, embedding models) has changed. Otherwise its old chunks are deleted
first, so stale chunks never linger in the index.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass

from docchat.chunking import CHUNKER_VERSION, chunk_document, doc_id_for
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

    def index_hash(self, doc: LoadedDocument) -> str:
        """Fingerprint of the file content plus everything that shapes its chunks."""
        config = (f"{doc.content_hash}|chunker={CHUNKER_VERSION}|"
                  f"size={self.settings.chunk_size}|overlap={self.settings.chunk_overlap}|"
                  f"dense={self.embedder.name}|sparse={self.sparse.name}")
        return hashlib.sha256(config.encode()).hexdigest()

    def ingest(self, doc: LoadedDocument, force: bool = False) -> IngestResult:
        started = time.perf_counter()
        doc_id = doc_id_for(doc.source)
        existing = self.store.document_hash(doc_id)
        fingerprint = self.index_hash(doc)
        if existing == fingerprint and not force:
            return IngestResult(doc.source, doc_id, "unchanged")

        chunks = chunk_document(doc, self.settings.chunk_size, self.settings.chunk_overlap)
        if existing is not None:
            self.store.delete_document(doc_id)
        if not chunks:
            return IngestResult(doc.source, doc_id, "empty")

        texts = [c.embedding_text() for c in chunks]
        dense = self.embedder.embed_documents(texts)
        sparse = self.sparse.encode_documents(texts)
        self.store.upsert(chunks, dense, sparse, content_hash=fingerprint)
        result = IngestResult(doc.source, doc_id, "updated" if existing else "indexed",
                              len(chunks), round(time.perf_counter() - started, 3))
        log.info("%s: %s (%d chunks, %.2fs)", doc.source, result.status, result.chunks,
                 result.seconds)
        return result
