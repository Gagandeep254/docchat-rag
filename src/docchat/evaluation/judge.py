"""LLM-as-a-judge metrics for generated answers.

One judge call per answer returns a structured verdict:

* faithfulness — the answer is split into atomic claims and each claim is
  checked against the retrieved context only. Score = supported / total.
  This is the hallucination metric.
* relevance    — does the answer address the question? (1-5 -> 0-1)
* correctness  — agreement with the human reference answer (1-5 -> 0-1)

Abstention and citation precision (share of cited chunks that are labelled
relevant) are scored deterministically, without the judge.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator

from docchat.evaluation.dataset import EvalCase, is_relevant
from docchat.llm import LLM, generate_json
from docchat.models import Answer
from docchat.prompts import format_sources

JUDGE_SYSTEM = """You are a strict evaluator of answers produced by a retrieval-augmented \
assistant. You check answers against evidence; you never use outside knowledge to \
excuse an unsupported claim.

Instructions:
- Split the ANSWER into its atomic factual claims (ignore citation markers like [1]).
- For each claim, decide whether the CONTEXT explicitly supports it (supported=true) \
or not (supported=false). Paraphrases are fine; added facts, numbers or conclusions \
not in the CONTEXT are unsupported.
- relevance (1-5): how directly and completely the ANSWER addresses the QUESTION.
- correctness (1-5): agreement of the ANSWER with the REFERENCE answer on the facts \
that matter (5 = same key facts, 3 = partially right or missing key facts, 1 = wrong).
- Keep `reasoning` to one or two sentences."""


class Claim(BaseModel):
    claim: str
    supported: bool

    @field_validator("supported", mode="before")
    @classmethod
    def _lenient_bool(cls, v):
        # Small judge models write things like "supported=true" or "Yes".
        if isinstance(v, str):
            text = v.strip().lower()
            if any(w in text for w in ("unsupported", "false", "no", "not")):
                return False
            if any(w in text for w in ("true", "yes", "supported")):
                return True
        return v


class Verdict(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    relevance: int = Field(ge=1, le=5)
    correctness: int = Field(ge=1, le=5)
    reasoning: str = ""

    @field_validator("relevance", "correctness", mode="before")
    @classmethod
    def _lenient_score(cls, v):
        # Accept "4", "4/5" or 4.0 from small judge models; clamp to the 1-5 scale.
        if isinstance(v, str) and (m := re.search(r"\d+(\.\d+)?", v)):
            v = float(m.group())
        if isinstance(v, float):
            v = round(v)
        if isinstance(v, int):
            return min(5, max(1, v))
        return v


def judge_prompt(case: EvalCase, answer: Answer) -> str:
    return (f"QUESTION:\n{case.question}\n\n"
            f"CONTEXT:\n{format_sources(answer.contexts)}\n\n"
            f"ANSWER:\n{answer.answer}\n\n"
            f"REFERENCE:\n{case.reference_answer or '(none)'}")


def judge_answer(llm: LLM, case: EvalCase, answer: Answer) -> dict:
    """Return per-case generation metrics (0-1) plus the judge's explanation."""
    result: dict = {
        "abstained": answer.abstained,
        "abstention_correct": answer.abstained != case.answerable,
        "has_citation": bool(answer.citations) if not answer.abstained else None,
    }
    if not case.answerable:
        # Nothing to judge: the right behaviour is to say "not in the documents".
        return result
    if answer.citations:
        by_id = {r.chunk.id: r.chunk for r in answer.contexts}
        cited = [by_id[c.chunk_id] for c in answer.citations if c.chunk_id in by_id]
        if cited:
            result["citation_precision"] = sum(is_relevant(case, c) for c in cited) / len(cited)
    if answer.abstained:
        result.update(faithfulness=1.0, relevance=0.0, correctness=0.0,
                      judge_reasoning="Abstained on an answerable question.")
        return result

    verdict = generate_json(llm, system=JUDGE_SYSTEM, prompt=judge_prompt(case, answer),
                            schema=Verdict)
    supported = sum(c.supported for c in verdict.claims)
    result.update(
        faithfulness=supported / len(verdict.claims) if verdict.claims else 1.0,
        relevance=(verdict.relevance - 1) / 4,
        correctness=(verdict.correctness - 1) / 4,
        unsupported_claims=[c.claim for c in verdict.claims if not c.supported],
        judge_reasoning=verdict.reasoning,
    )
    return result
