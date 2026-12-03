"""Core data types shared across ingestion, retrieval, generation and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from pydantic import BaseModel


@dataclass
class LoadedDocument:
    source: str  # file name, used as the stable document key
    title: str
    pages: list[tuple[int | None, str]]  # (page number or None, text)
    content_hash: str = ""


@dataclass
class Chunk:
    id: str  # deterministic UUID (doc + index), so re-ingesting overwrites in place
    doc_id: str
    source: str
    title: str
    text: str
    chunk_index: int
    page: int | None = None
    section: str | None = None
    start_char: int = 0

    def embedding_text(self) -> str:
        """Text that gets embedded: the chunk plus a contextual header.

        Prefixing title/section helps chunks like "It is 30 days." stay findable.
        """
        header = " > ".join(x for x in (self.title, self.section) if x)
        return f"{header}\n{self.text}" if header else self.text

    def payload(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> Chunk:
        return cls(**{k: payload.get(k) for k in cls.__dataclass_fields__})


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float  # final score used for ordering (RRF, rerank or raw similarity)
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rerank_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.chunk.id, "source": self.chunk.source, "title": self.chunk.title,
            "page": self.chunk.page, "section": self.chunk.section,
            "chunk_index": self.chunk.chunk_index, "text": self.chunk.text,
            "score": round(self.score, 4), "dense_rank": self.dense_rank,
            "sparse_rank": self.sparse_rank,
            "rerank_score": None if self.rerank_score is None else round(self.rerank_score, 4),
        }


@dataclass
class Citation:
    number: int  # the [n] marker used in the answer
    source: str
    title: str
    page: int | None
    section: str | None
    chunk_id: str
    snippet: str


@dataclass
class Answer:
    question: str
    standalone_question: str
    answer: str
    citations: list[Citation]
    contexts: list[RetrievedChunk]
    abstained: bool
    trace_id: str
    timings_ms: dict[str, float] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "standalone_question": self.standalone_question,
            "answer": self.answer,
            "abstained": self.abstained,
            "citations": [asdict(c) for c in self.citations],
            "contexts": [c.to_dict() for c in self.contexts],
            "trace_id": self.trace_id,
            "timings_ms": self.timings_ms,
            "usage": self.usage,
        }


class ChatMessage(BaseModel):
    role: str  # "user" | "assistant"
    content: str
