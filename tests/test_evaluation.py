import json

import pytest

from docchat.config import PROJECT_ROOT
from docchat.evaluation import runner
from docchat.evaluation.dataset import EvalCase, is_relevant, load_cases
from docchat.evaluation.judge import Claim, Verdict, judge_answer
from docchat.evaluation.metrics import retrieval_metrics
from docchat.llm import LLMError, generate_json
from docchat.models import Answer, Chunk
from tests.conftest import FakeLLM


def _c(text: str, source: str = "a.md") -> Chunk:
    return Chunk(id=text, doc_id="d", source=source, title="t", text=text, chunk_index=0)


CASE = EvalCase(id="x", question="q", sources=["a.md"], evidence=["6 hours", "35 days"])


def test_relevance_by_evidence_not_ids():
    assert is_relevant(CASE, _c("backed up every 6  hours"))  # whitespace-insensitive
    assert not is_relevant(CASE, _c("backed up every 6 hours", source="b.md"))
    assert not is_relevant(CASE, _c("unrelated"))


def test_retrieval_metrics():
    m = retrieval_metrics(CASE, [_c("noise"), _c("every 6 hours"), _c("kept 35 days")])
    assert m["hit"] == 1.0
    assert m["mrr"] == 0.5
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == 1.0
    assert 0 < m["ndcg"] < 1
    miss = retrieval_metrics(CASE, [_c("noise")])
    assert miss == {"hit": 0.0, "mrr": 0.0, "precision": 0.0, "recall": 0.0, "ndcg": 0.0}


def test_generate_json_retries_then_succeeds():
    good = Verdict(claims=[Claim(claim="a", supported=True)], relevance=5,
                   correctness=4).model_dump_json()
    llm = FakeLLM(replies=["not json at all", f"Here you go:\n```json\n{good}\n```"])
    v = generate_json(llm, system="s", prompt="p", schema=Verdict)
    assert v.correctness == 4 and len(llm.calls) == 2


def test_generate_json_gives_up():
    with pytest.raises(LLMError):
        generate_json(FakeLLM(default="nope"), system="s", prompt="p", schema=Verdict)


def _answer(text: str, abstained: bool = False) -> Answer:
    return Answer(question="q", standalone_question="q", answer=text, citations=[],
                  contexts=[], abstained=abstained, trace_id="t")


def test_judge_scores_faithfulness():
    verdict = Verdict(claims=[Claim(claim="a", supported=True),
                              Claim(claim="b", supported=False)],
                      relevance=5, correctness=3, reasoning="half right")
    scores = judge_answer(FakeLLM(replies=[verdict.model_dump_json()]), CASE, _answer("x"))
    assert scores["faithfulness"] == 0.5
    assert scores["relevance"] == 1.0 and scores["correctness"] == 0.5
    assert scores["unsupported_claims"] == ["b"]


def test_judge_abstention_rules():
    unanswerable = EvalCase(id="u", question="q", answerable=False)
    llm = FakeLLM()
    assert judge_answer(llm, unanswerable, _answer("no", abstained=True))[
        "abstention_correct"]
    wrong = judge_answer(llm, CASE, _answer("no", abstained=True))
    assert not wrong["abstention_correct"] and wrong["correctness"] == 0.0
    assert llm.calls == []  # abstentions never cost a judge call


def test_golden_set_is_valid_and_labels_match_corpus(system):
    cases = load_cases(PROJECT_ROOT / "evals" / "golden.json")
    assert len(cases) >= 30 and any(not c.answerable for c in cases)
    # Every evidence phrase must exist verbatim in the indexed corpus, so the
    # labels cannot silently rot when the documents change.
    report = runner.eval_retrieval(system, cases, ["hybrid"], top_k=50)
    corpus = " ".join(
        p.payload["text"].lower() for p in
        system.store.client.scroll(system.store.collection, limit=10_000)[0])
    corpus = " ".join(corpus.split())
    for case in cases:
        for phrase in case.evidence:
            assert " ".join(phrase.lower().split()) in corpus, (case.id, phrase)
    assert report["hybrid"]["metrics"]["hit"] > 0.6


def test_full_run_and_report(system, tmp_path):
    cases = [
        EvalCase(id="ok", question="How often are backups taken?", sources=[
            "security_policy.md"], evidence=["backed up every 6 hours"],
            reference_answer="Every 6 hours."),
        EvalCase(id="no", question="Who is the CEO?", answerable=False),
    ]
    verdict = Verdict(claims=[Claim(claim="6h", supported=True)], relevance=5,
                      correctness=5).model_dump_json()
    system._llm = FakeLLM(replies=["Every 6 hours [1].",
                                    "I couldn't find the answer to that in the provided "
                                    "documents."])
    report = runner.run(system, cases, modes=["dense", "hybrid"], top_k=4, generate=True,
                        judge=FakeLLM(replies=[verdict]), gen_mode="hybrid")
    gen = report["generation"]["metrics"]
    assert gen["faithfulness"] == 1.0 and gen["abstention_accuracy"] == 1.0
    assert report["failures"] == []
    md = runner.to_markdown(report)
    assert "| dense |" in md and "all thresholds met" in md
    folder = runner.save(report, tmp_path)
    assert json.loads((folder / "report.json").read_text())["n_cases"] == 2


def test_threshold_failures():
    report = {"primary_mode": "hybrid",
              "retrieval": {"hybrid": {"metrics": {"hit": 0.5}}},
              "generation": {"metrics": {"faithfulness": 0.9}}}
    fails = runner.check_thresholds(report, {"retrieval.hit": 0.8,
                                             "generation.faithfulness": 0.8})
    assert fails == ["retrieval.hit 0.500 < 0.8"]


def test_citation_precision_is_deterministic():
    from docchat.models import Citation, RetrievedChunk

    good, bad = _c("kept 35 days"), _c("unrelated")
    answer = Answer(question="q", standalone_question="q", answer="x [1][2]",
                    citations=[Citation(1, "a.md", "t", None, None, good.id, ""),
                               Citation(2, "a.md", "t", None, None, bad.id, "")],
                    contexts=[RetrievedChunk(good, 1.0), RetrievedChunk(bad, 0.5)],
                    abstained=False, trace_id="t")
    verdict = Verdict(claims=[], relevance=5, correctness=5).model_dump_json()
    assert judge_answer(FakeLLM(replies=[verdict]), CASE, answer)["citation_precision"] == 0.5


def test_verdict_tolerates_small_model_formatting():
    v = Verdict.model_validate({
        "claims": [{"claim": "a", "supported": "supported=true"},
                   {"claim": "b", "supported": "No"},
                   {"claim": "c", "supported": "unsupported"}],
        "relevance": "4/5", "correctness": 7})
    assert [c.supported for c in v.claims] == [True, False, False]
    assert (v.relevance, v.correctness) == (4, 5)


def test_parse_json_picks_the_object_that_fits():
    """Regression: a judge emitted a claim object followed by the verdict."""
    from docchat.llm import parse_json_as

    good = Verdict(claims=[Claim(claim="a", supported=True)], relevance=4,
                   correctness=3).model_dump_json()
    text = 'Claims:\n{"claim": "x", "supported": "supported=true"}\nVerdict:\n' + good + " done"
    assert parse_json_as(text, Verdict).correctness == 3
    with pytest.raises(ValueError):
        parse_json_as("no json here", Verdict)
