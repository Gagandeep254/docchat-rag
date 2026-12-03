"""Deterministic retrieval metrics (no LLM needed, so they are free and exact)."""

from __future__ import annotations

import math

from docchat.evaluation.dataset import EvalCase, evidence_found, is_relevant
from docchat.models import Chunk


def retrieval_metrics(case: EvalCase, retrieved: list[Chunk]) -> dict[str, float]:
    """Metrics for one answerable case.

    * hit       — at least one relevant chunk retrieved
    * mrr       — 1 / rank of the first relevant chunk
    * precision — share of retrieved chunks that are relevant (context precision)
    * recall    — share of the case's evidence phrases covered (context recall)
    * ndcg      — rank-aware quality, binary relevance
    """
    rel = [is_relevant(case, c) for c in retrieved]
    first = next((i for i, r in enumerate(rel, start=1) if r), None)
    dcg = sum(1 / math.log2(i + 1) for i, r in enumerate(rel, start=1) if r)
    ideal_n = min(len(retrieved), max(1, sum(rel)))
    idcg = sum(1 / math.log2(i + 1) for i in range(1, ideal_n + 1))
    return {
        "hit": 1.0 if first else 0.0,
        "mrr": 1.0 / first if first else 0.0,
        "precision": sum(rel) / len(retrieved) if retrieved else 0.0,
        "recall": evidence_found(case, retrieved),
        "ndcg": dcg / idcg if idcg else 0.0,
    }


def mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def aggregate(rows: list[dict[str, float]]) -> dict[str, float | None]:
    keys = sorted({k for r in rows for k in r})
    return {k: mean([r.get(k) for r in rows]) for k in keys}
