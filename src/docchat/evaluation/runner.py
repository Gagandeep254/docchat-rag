"""Run the evaluation suite and write a Markdown + JSON report.

Two stages:

1. Retrieval eval (free, deterministic): every retrieval mode on every
   answerable case -> hit rate, MRR, precision, recall, nDCG, latency.
2. Generation eval (uses the LLM): full RAG answers for one mode, scored by
   an LLM judge (faithfulness, relevance, correctness) plus deterministic
   checks (abstention accuracy, citation rate).

Thresholds turn the report into a quality gate for CI (non-zero exit on regression).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from docchat.config import RetrievalMode
from docchat.evaluation.dataset import EvalCase
from docchat.evaluation.judge import judge_answer
from docchat.evaluation.metrics import aggregate, mean, retrieval_metrics
from docchat.llm import LLM
from docchat.system import RAGSystem

log = logging.getLogger(__name__)

ALL_MODES: list[RetrievalMode] = ["dense", "sparse", "hybrid", "hybrid_rerank"]
DEFAULT_THRESHOLDS = {
    "retrieval.hit": 0.85,
    "generation.faithfulness": 0.85,
    "generation.abstention_accuracy": 0.8,
}


def eval_retrieval(system: RAGSystem, cases: list[EvalCase], modes: list[RetrievalMode],
                   top_k: int) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for mode in modes:
        rows, per_case, latencies = [], [], []
        for case in cases:
            if not case.answerable:
                continue
            query = case.standalone_question or case.question
            t = time.perf_counter()
            hits = system.retriever.retrieve(query, top_k=top_k, mode=mode)
            latencies.append((time.perf_counter() - t) * 1000)
            m = retrieval_metrics(case, [h.chunk for h in hits])
            rows.append(m)
            per_case.append({"id": case.id, **m,
                             "retrieved": [f"{h.chunk.source}#{h.chunk.chunk_index}"
                                           for h in hits]})
        results[mode] = {"metrics": {**aggregate(rows),
                                     "latency_ms": mean(latencies)},
                         "cases": per_case}
    return results


def eval_generation(system: RAGSystem, judge: LLM, cases: list[EvalCase],
                    mode: RetrievalMode, top_k: int,
                    progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    per_case = []
    for i, case in enumerate(cases, start=1):
        if progress:
            progress(f"[{i}/{len(cases)}] {case.id}")
        try:
            answer = system.chat.ask(case.question, history=case.history, mode=mode,
                                     top_k=top_k)
            scores = judge_answer(judge, case, answer)
            per_case.append({
                "id": case.id, "question": case.question, "answerable": case.answerable,
                "answer": answer.answer, "standalone_question": answer.standalone_question,
                "cited_sources": sorted({c.source for c in answer.citations}),
                "latency_ms": answer.timings_ms.get("total_ms"),
                "tokens": answer.usage.get("input_tokens", 0) + answer.usage.get(
                    "output_tokens", 0),
                **scores,
            })
        except Exception as e:  # keep going: one failed case must not sink the run
            log.exception("case %s failed", case.id)
            per_case.append({"id": case.id, "question": case.question, "error": str(e)})

    ok = [r for r in per_case if "error" not in r]
    answerable = [r for r in ok if r["answerable"]]
    metrics = {
        "faithfulness": mean([r.get("faithfulness") for r in answerable
                              if not r["abstained"]]),
        "relevance": mean([r.get("relevance") for r in answerable]),
        "correctness": mean([r.get("correctness") for r in answerable]),
        "abstention_accuracy": mean([1.0 if r["abstention_correct"] else 0.0 for r in ok]),
        "citation_rate": mean([1.0 if r["has_citation"] else 0.0 for r in ok
                               if r.get("has_citation") is not None]),
        "citation_precision": mean([r.get("citation_precision") for r in answerable]),
        "latency_ms": mean([r["latency_ms"] for r in ok]),
        "avg_tokens": mean([r["tokens"] for r in ok]),
        "errors": len(per_case) - len(ok),
    }
    return {"mode": mode, "metrics": metrics, "cases": per_case}


def check_thresholds(report: dict[str, Any], thresholds: dict[str, float]) -> list[str]:
    """Return human-readable failures, e.g. 'generation.faithfulness 0.71 < 0.85'."""
    failures = []
    for key, minimum in thresholds.items():
        stage, metric = key.split(".", 1)
        if stage == "retrieval":
            mode = report.get("primary_mode")
            value = report.get("retrieval", {}).get(mode, {}).get("metrics", {}).get(metric)
        else:
            value = report.get("generation", {}).get("metrics", {}).get(metric)
        if value is None:
            continue
        if value < minimum:
            failures.append(f"{key} {value:.3f} < {minimum}")
    return failures


def run(system: RAGSystem, cases: list[EvalCase], *, modes: list[RetrievalMode],
        top_k: int, generate: bool, judge: LLM | None, gen_mode: RetrievalMode,
        thresholds: dict[str, float] | None = None,
        progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "n_cases": len(cases),
        "n_answerable": sum(c.answerable for c in cases),
        "top_k": top_k,
        "primary_mode": gen_mode,
        "config": {
            "embedding_model": system.embedder.name, "sparse_model": system.sparse.name,
            "chunk_size": system.settings.chunk_size,
            "chunk_overlap": system.settings.chunk_overlap,
            "chunks_indexed": system.store.count(),
        },
    }
    if progress:
        progress("Retrieval eval: " + ", ".join(modes))
    report["retrieval"] = eval_retrieval(system, cases, modes, top_k)
    if generate:
        if judge is None:
            raise ValueError("generation eval needs a judge LLM")
        report["config"].update(llm=system.llm.model, judge=judge.model)
        report["generation"] = eval_generation(system, judge, cases, gen_mode, top_k, progress)
    report["failures"] = check_thresholds(report, thresholds or DEFAULT_THRESHOLDS)
    return report


# --------------------------------------------------------------------------- reporting


def _fmt(v: Any) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.3f}" if v <= 1.0 else f"{v:.0f}"
    return str(v)


def to_markdown(report: dict[str, Any]) -> str:
    lines = [f"# RAG evaluation — {report['timestamp']}", "",
             f"{report['n_cases']} cases ({report['n_answerable']} answerable), "
             f"top_k={report['top_k']}", "",
             "Config: " + ", ".join(f"`{k}={v}`" for k, v in report["config"].items()), "",
             "## Retrieval", "",
             "| mode | hit@k | MRR | precision | recall | nDCG | latency ms |",
             "|---|---|---|---|---|---|---|"]
    for mode, r in report["retrieval"].items():
        m = r["metrics"]
        lines.append(f"| {mode} | {_fmt(m.get('hit'))} | {_fmt(m.get('mrr'))} | "
                     f"{_fmt(m.get('precision'))} | {_fmt(m.get('recall'))} | "
                     f"{_fmt(m.get('ndcg'))} | {_fmt(m.get('latency_ms'))} |")
    if gen := report.get("generation"):
        m = gen["metrics"]
        lines += ["", f"## Generation (`{gen['mode']}`)", "",
                  "| metric | value |", "|---|---|"]
        lines += [f"| {k} | {_fmt(v)} |" for k, v in m.items()]
        bad = [c for c in gen["cases"] if c.get("error") or c.get("unsupported_claims")
               or c.get("abstention_correct") is False or (c.get("correctness") or 1) < 0.5]
        if bad:
            lines += ["", "### Cases to inspect", ""]
            for c in bad:
                why = (c.get("error") or c.get("judge_reasoning")
                       or ("wrong abstention" if c.get("abstention_correct") is False else ""))
                lines.append(f"- **{c['id']}** — {c['question']}  \n  {why}")
                for claim in c.get("unsupported_claims", []):
                    lines.append(f"  - unsupported: _{claim}_")
    lines += ["", "## Quality gate", ""]
    lines += ([f"- ❌ {f}" for f in report["failures"]] if report["failures"]
              else ["- ✅ all thresholds met"])
    return "\n".join(lines) + "\n"


def save(report: dict[str, Any], out_dir: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = out_dir / stamp
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report, indent=2, default=str),
                                        encoding="utf-8")
    (folder / "report.md").write_text(to_markdown(report), encoding="utf-8")
    (out_dir / "latest.json").write_text(json.dumps(report, indent=2, default=str),
                                         encoding="utf-8")
    return folder
