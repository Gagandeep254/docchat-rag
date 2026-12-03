from __future__ import annotations

from collections.abc import Iterator

import pytest

from docchat.config import PROJECT_ROOT, Settings
from docchat.llm import Usage
from docchat.store import VectorStore
from docchat.system import RAGSystem

DOCS = PROJECT_ROOT / "data" / "docs"


class FakeLLM:
    """Scripted stand-in: returns queued replies (or a default) and records calls."""

    model = "fake-model"

    def __init__(self, replies: list[str] | None = None, default: str = "Answer [1]."):
        self.replies = list(replies or [])
        self.default = default
        self.calls: list[dict] = []
        self.usage = Usage()

    def generate(self, *, system: str, messages: list[dict]) -> str:
        self.calls.append({"system": system, "messages": messages})
        self.usage.add(10, 5)
        return self.replies.pop(0) if self.replies else self.default

    def stream(self, *, system: str, messages: list[dict]) -> Iterator[str]:
        text = self.generate(system=system, messages=messages)
        for i in range(0, len(text), 7):
            yield text[i:i + 7]


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(embedder="hash", qdrant_url=None, qdrant_path=tmp_path / "qdrant",
                    traces_dir=tmp_path / "traces", provider="ollama", top_k=4,
                    candidate_k=10, chunk_size=600, chunk_overlap=100)


@pytest.fixture
def make_system(settings):
    def _make(llm: FakeLLM | None = None) -> RAGSystem:
        store = VectorStore.connect(url=None, path=None, collection="test", dim=384)
        return RAGSystem(settings, llm=llm or FakeLLM(), store=store)
    return _make


@pytest.fixture
def system(make_system) -> RAGSystem:
    s = make_system()
    s.ingest_path(DOCS)
    return s
