"""Wire the components together. The API, CLI, UI and evals all build from here."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

from docchat.chat import ChatEngine
from docchat.config import Settings
from docchat.embeddings import make_embedder, make_reranker, make_sparse
from docchat.ingest import Ingestor, IngestResult
from docchat.llm import LLM, make_llm
from docchat.loaders import iter_files, load_bytes, load_path
from docchat.retriever import Retriever
from docchat.store import VectorStore


class RAGSystem:
    def __init__(self, settings: Settings, llm: LLM | None = None,
                 store: VectorStore | None = None):
        self.settings = settings
        self.embedder = make_embedder(settings)
        self.sparse = make_sparse(settings)
        self.store = store or VectorStore.connect(
            url=settings.qdrant_url, path=settings.qdrant_path,
            collection=settings.collection, dim=self.embedder.dim,
            api_key=settings.qdrant_api_key)
        self.ingestor = Ingestor(settings, self.store, self.embedder, self.sparse)
        self._llm = llm

    @cached_property
    def retriever(self) -> Retriever:
        return Retriever(self.settings, self.store, self.embedder, self.sparse,
                         reranker=lambda: make_reranker(self.settings))

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = make_llm(self.settings)
        return self._llm

    @cached_property
    def chat(self) -> ChatEngine:
        return ChatEngine(self.settings, self.retriever, self.llm)

    # ------------------------------------------------------------------ ingestion helpers

    def ingest_path(self, path: Path, force: bool = False) -> list[IngestResult]:
        return [self.ingestor.ingest(load_path(p), force=force) for p in iter_files(path)]

    def ingest_upload(self, filename: str, data: bytes, force: bool = False) -> IngestResult:
        return self.ingestor.ingest(load_bytes(filename, data), force=force)
