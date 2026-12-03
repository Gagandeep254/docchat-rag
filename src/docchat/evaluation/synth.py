"""Bootstrap an eval set from your own documents.

Samples chunks from the index and asks the LLM to write a question that the
chunk answers, a reference answer and a verbatim evidence phrase. The output
is a *draft*: review it by hand before treating it as ground truth.
"""

from __future__ import annotations

import random

from pydantic import BaseModel

from docchat.llm import LLM, LLMError, generate_json
from docchat.models import Chunk
from docchat.store import VectorStore

SYNTH_SYSTEM = """You write evaluation questions for a document Q&A system. Given one \
excerpt, write a realistic question a user might ask that this excerpt answers fully. \
Do not mention "the excerpt" or "the document" in the question. Provide a short \
reference answer and one short evidence phrase (3-10 words) copied VERBATIM from the \
excerpt that contains the key fact."""


class SynthCase(BaseModel):
    question: str
    reference_answer: str
    evidence: str


def sample_chunks(store: VectorStore, n: int, seed: int = 0, min_chars: int = 200
                  ) -> list[Chunk]:
    chunks: list[Chunk] = []
    offset = None
    while True:
        points, offset = store.client.scroll(store.collection, limit=256, offset=offset,
                                             with_payload=True)
        chunks += [Chunk.from_payload(p.payload) for p in points]
        if offset is None:
            break
    chunks = [c for c in chunks if len(c.text) >= min_chars]
    random.Random(seed).shuffle(chunks)
    return chunks[:n]


def synthesize(llm: LLM, store: VectorStore, n: int = 20, seed: int = 0) -> list[dict]:
    cases = []
    for i, chunk in enumerate(sample_chunks(store, n, seed), start=1):
        try:
            s = generate_json(llm, system=SYNTH_SYSTEM, schema=SynthCase,
                              prompt=f"Document: {chunk.title}\n\nExcerpt:\n{chunk.text}")
        except LLMError:
            continue
        evidence = [s.evidence] if s.evidence.lower() in chunk.text.lower() else []
        cases.append({
            "id": f"synth-{i:03d}", "question": s.question, "answerable": True,
            "reference_answer": s.reference_answer, "sources": [chunk.source],
            "evidence": evidence, "tags": ["synthetic", "needs-review"],
        })
    return cases
