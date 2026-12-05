"""The RAG chat engine: rewrite -> retrieve -> generate -> cite -> trace."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import Iterator
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from docchat import prompts
from docchat.config import RetrievalMode, Settings
from docchat.llm import LLM
from docchat.models import Answer, Citation, RetrievedChunk
from docchat.retriever import Retriever

log = logging.getLogger(__name__)

CITATION_RE = re.compile(r"\[(\d{1,2})\]")
GROUPED_CITATION_RE = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})+)\]")


def split_grouped_citations(answer: str) -> str:
    """"[1, 2]" -> "[1][2]": larger models often group markers, and every other step
    (source list, dangling-marker removal) works on single markers."""
    return GROUPED_CITATION_RE.sub(
        lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")), answer)


def is_abstention(answer: str) -> bool:
    return prompts.NO_ANSWER[:40].lower() in answer.lower()


def has_substance(answer: str) -> bool:
    """False for empty or citation-only output such as "[1]" (seen from small models)."""
    # Any real word counts: "Yes [1]." is a valid (short) answer.
    return bool(re.search(r"[A-Za-z0-9]", CITATION_RE.sub(" ", answer)))


def finalize(answer: str, n_sources: int | None = None) -> str:
    """Normalise model output before it is shown.

    * Citation markers that point at no source (e.g. "[3]" when two sources
      were given) are removed, so the answer never shows a dangling reference.
    * An answer with no content (e.g. a bare "[1]") becomes an explicit abstention.
    """
    answer = split_grouped_citations(answer.strip())
    if n_sources is not None:
        answer = CITATION_RE.sub(
            lambda m: m.group(0) if 1 <= int(m.group(1)) <= n_sources else "", answer)
        answer = re.sub(r"[ \t]+([.,;:!?])", r"\1", answer)
        answer = re.sub(r"[ \t]{2,}", " ", answer).strip()
    return answer if has_substance(answer) else prompts.NO_ANSWER


def extract_citations(answer: str, contexts: list[RetrievedChunk]
                      ) -> tuple[list[Citation], list[int]]:
    """Map [n] markers to source chunks. Returns (valid citations, invalid numbers)."""
    seen: list[int] = []
    for m in CITATION_RE.finditer(split_grouped_citations(answer)):
        n = int(m.group(1))
        if n not in seen:
            seen.append(n)
    valid, invalid = [], []
    for n in seen:
        if 1 <= n <= len(contexts):
            c = contexts[n - 1].chunk
            snippet = c.text if len(c.text) <= 300 else c.text[:300].rsplit(" ", 1)[0] + "…"
            valid.append(Citation(n, c.source, c.title, c.page, c.section, c.id, snippet))
        else:
            invalid.append(n)
    return valid, invalid


class ChatEngine:
    def __init__(self, settings: Settings, retriever: Retriever, llm: LLM):
        self.settings = settings
        self.retriever = retriever
        self.llm = llm

    # ------------------------------------------------------------------ steps

    def condense(self, question: str, history: list[dict]) -> str:
        """Turn a follow-up ("what about the Pro plan?") into a standalone query."""
        history = history[-self.settings.history_turns:]
        if not history:
            return question
        rewritten = self.llm.generate(
            system=prompts.CONDENSE_SYSTEM,
            messages=[{"role": "user", "content": prompts.condense_prompt(history, question)}],
        ).strip().strip('"')
        return rewritten or question

    def _gate(self, contexts: list[RetrievedChunk]) -> bool:
        """True when retrieval found nothing usable, so we abstain without an LLM call."""
        if not contexts:
            return True
        threshold = self.settings.min_rerank_score
        top = contexts[0].rerank_score
        return threshold is not None and top is not None and top < threshold

    # ------------------------------------------------------------------ public API

    def ask(self, question: str, history: list[dict] | None = None,
            mode: RetrievalMode | None = None, top_k: int | None = None,
            sources: list[str] | None = None) -> Answer:
        events = list(self.ask_stream(question, history, mode, top_k, sources))
        return events[-1]["answer"]

    def ask_stream(self, question: str, history: list[dict] | None = None,
                   mode: RetrievalMode | None = None, top_k: int | None = None,
                   sources: list[str] | None = None) -> Iterator[dict[str, Any]]:
        """Yield events: ``sources`` once, ``token`` many times, then ``done``.

        A ``replace`` event before ``done`` means the streamed text was unusable
        (e.g. a bare "[1]") and clients should show ``text`` instead.
        """
        trace_id = uuid.uuid4().hex[:12]
        timings: dict[str, float] = {}
        usage_before = self.llm.usage.snapshot()
        t0 = time.perf_counter()

        standalone = self.condense(question, history or [])
        timings["condense_ms"] = _ms(t0)

        t = time.perf_counter()
        contexts = self.retriever.retrieve(standalone, top_k=top_k, mode=mode, sources=sources)
        timings["retrieve_ms"] = _ms(t)
        yield {"type": "sources", "standalone_question": standalone,
               "contexts": [c.to_dict() for c in contexts]}

        t = time.perf_counter()
        invalid: list[int] = []  # citation numbers the model made up (kept in the trace)
        if self._gate(contexts):
            text = prompts.NO_ANSWER
            yield {"type": "token", "text": text}
        else:
            parts = []
            for delta in self.llm.stream(
                    system=prompts.ANSWER_SYSTEM,
                    messages=[{"role": "user",
                               "content": prompts.answer_prompt(standalone, contexts)}]):
                parts.append(delta)
                yield {"type": "token", "text": delta}
            streamed = "".join(parts).strip()
            _, invalid = extract_citations(streamed, contexts)
            text = finalize(streamed, n_sources=len(contexts))
            if text != streamed:
                # The streamed text needed cleaning; tell clients to show the final version.
                log.warning("model output %r normalised to %r", streamed[:80], text[:80])
                yield {"type": "replace", "text": text}
        timings["generate_ms"] = _ms(t)
        timings["total_ms"] = _ms(t0)

        citations, _ = extract_citations(text, contexts)
        usage_after = self.llm.usage.snapshot()
        answer = Answer(
            question=question, standalone_question=standalone, answer=text,
            citations=citations, contexts=contexts, abstained=is_abstention(text),
            trace_id=trace_id, timings_ms=timings,
            usage={k: usage_after[k] - usage_before[k] for k in usage_after},
        )
        self._save_trace(answer, mode or self.settings.retrieval_mode, invalid)
        yield {"type": "done", "answer": answer}

    # ------------------------------------------------------------------ observability

    def _save_trace(self, answer: Answer, mode: str, invalid_citations: list[int]) -> None:
        log.info("trace=%s mode=%s contexts=%d citations=%d abstained=%s total=%.0fms",
                 answer.trace_id, mode, len(answer.contexts), len(answer.citations),
                 answer.abstained, answer.timings_ms.get("total_ms", 0))
        if not self.settings.save_traces:
            return
        now = datetime.now(UTC)
        folder = self.settings.traces_dir / now.strftime("%Y-%m-%d")
        folder.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": now.isoformat(), "retrieval_mode": mode, "model": self.llm.model,
            "invalid_citations": invalid_citations, **answer.to_dict(),
            "citations": [asdict(c) for c in answer.citations],
        }
        (folder / f"{answer.trace_id}.json").write_text(json.dumps(record, indent=2),
                                                        encoding="utf-8")


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
