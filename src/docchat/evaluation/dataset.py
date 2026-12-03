"""Golden evaluation dataset.

Relevance is labelled by *evidence*, not chunk ids, so labels survive any
change to chunk size or overlap: a retrieved chunk is relevant when it comes
from one of ``sources`` and contains at least one ``evidence`` phrase
(case-insensitive). With no evidence phrases, the source alone decides.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from docchat.models import Chunk


class EvalCase(BaseModel):
    id: str
    question: str
    answerable: bool = True
    reference_answer: str = ""
    sources: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    history: list[dict] = Field(default_factory=list)  # for follow-up questions
    # For follow-ups: the resolved question, used to score retrieval without an LLM.
    standalone_question: str | None = None
    tags: list[str] = Field(default_factory=list)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


def is_relevant(case: EvalCase, chunk: Chunk) -> bool:
    if case.sources and chunk.source not in case.sources:
        return False
    if not case.evidence:
        return bool(case.sources)
    text = _norm(chunk.text)
    return any(_norm(e) in text for e in case.evidence)


def evidence_found(case: EvalCase, chunks: list[Chunk]) -> float:
    """Fraction of evidence phrases present somewhere in the retrieved chunks."""
    if not case.evidence:
        return 1.0 if any(is_relevant(case, c) for c in chunks) else 0.0
    texts = [_norm(c.text) for c in chunks if not case.sources or c.source in case.sources]
    hits = sum(any(_norm(e) in t for t in texts) for e in case.evidence)
    return hits / len(case.evidence)


def load_cases(path: Path) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(c) for c in raw]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate case ids")
    return cases
