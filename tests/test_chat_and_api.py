import json

from fastapi.testclient import TestClient

from docchat import api, prompts
from docchat.chat import extract_citations, is_abstention
from tests.conftest import DOCS, FakeLLM


def test_answer_with_citations_and_trace(make_system, settings):
    llm = FakeLLM(default="Backups are taken every 6 hours [1] and kept 35 days [1][9].")
    system = make_system(llm)
    system.ingest_path(DOCS)
    answer = system.chat.ask("How often are backups taken?")
    assert answer.citations and answer.citations[0].number == 1
    assert not answer.abstained
    assert answer.standalone_question == "How often are backups taken?"  # no history
    assert len(llm.calls) == 1  # no condense call without history
    user_prompt = llm.calls[0]["messages"][0]["content"]
    assert '<source id="1"' in user_prompt
    traces = list(settings.traces_dir.rglob("*.json"))
    assert len(traces) == 1
    record = json.loads(traces[0].read_text())
    assert record["invalid_citations"] == [9]


def test_follow_up_is_condensed(make_system):
    llm = FakeLLM(replies=["What is the RTO for Kestrelbase?", "The RTO is 4 hours [1]."])
    system = make_system(llm)
    system.ingest_path(DOCS)
    history = [{"role": "user", "content": "What is the RPO?"},
               {"role": "assistant", "content": "6 hours."}]
    answer = system.chat.ask("what about RTO?", history=history)
    assert answer.standalone_question == "What is the RTO for Kestrelbase?"
    assert len(llm.calls) == 2


def test_empty_index_abstains_without_llm(make_system):
    llm = FakeLLM()
    answer = make_system(llm).chat.ask("anything?")
    assert answer.abstained and answer.answer == prompts.NO_ANSWER
    assert llm.calls == []


def test_citation_parsing():
    assert is_abstention(prompts.NO_ANSWER + " The docs cover pricing only.")
    assert not is_abstention("The price is $9 [1].")
    valid, invalid = extract_citations("A [2]. B [1][2]. C [7].", contexts=[])
    assert valid == [] and invalid == [2, 1, 7]


def test_api_end_to_end(make_system, monkeypatch):
    llm = FakeLLM(default="The Team plan costs $9 per user per month [1].")
    system = make_system(llm)
    monkeypatch.setattr(api, "get_system", lambda: system)
    client = TestClient(api.app)

    r = client.post("/documents", files=[
        ("files", ("pricing.md", b"# Pricing\n\nThe Team plan costs $9 per user.")),
        ("files", ("virus.exe", b"MZ"))])
    statuses = {x["source"]: x["status"] for x in r.json()}
    assert statuses == {"pricing.md": "indexed", "virus.exe": "rejected"}

    assert client.get("/health").json()["chunks"] == 1
    assert client.get("/documents").json()[0]["source"] == "pricing.md"
    assert client.post("/search", json={"query": "team plan price"}).json()

    answer = client.post("/chat", json={"question": "Team price?"}).json()
    assert answer["citations"][0]["source"] == "pricing.md"

    with client.stream("POST", "/chat/stream", json={"question": "Team price?"}) as r:
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    assert events[0]["type"] == "sources" and events[-1]["type"] == "done"
    assert "".join(e["text"] for e in events if e["type"] == "token") == llm.default

    assert client.delete("/documents/pricing.md").status_code == 200
    assert client.delete("/documents/pricing.md").status_code == 404


def test_api_key_required_when_configured(make_system, monkeypatch):
    system = make_system()
    monkeypatch.setattr(api, "get_system", lambda: system)
    monkeypatch.setattr(api, "get_settings", lambda: system.settings.model_copy(
        update={"api_key": "s3cret"}))
    client = TestClient(api.app)
    assert client.get("/documents").status_code == 401
    assert client.get("/documents", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_citation_only_output_becomes_abstention(make_system):
    """Small models sometimes answer with just "[1]"; that must not reach the user."""
    llm = FakeLLM(default="[1]")
    system = make_system(llm)
    system.ingest_path(DOCS)
    events = list(system.chat.ask_stream("Who is the CEO?"))
    kinds = [e["type"] for e in events]
    assert "replace" in kinds and kinds[-1] == "done"
    answer = events[-1]["answer"]
    assert answer.abstained and answer.answer == prompts.NO_ANSWER
    assert answer.citations == []


def test_relevance_gate_skips_llm(make_system, settings):
    llm = FakeLLM()
    system = make_system(llm)
    system.ingest_path(DOCS)
    system.settings.min_rerank_score = 2.0  # overlap reranker scores are within 0..1
    answer = system.chat.ask("backups", mode="hybrid_rerank")
    assert answer.abstained and llm.calls == []
    system.settings.min_rerank_score = None
    assert not system.chat.ask("backups", mode="hybrid_rerank").abstained


def test_finalize_and_abstention_detection():
    from docchat.chat import finalize, has_substance

    assert not has_substance("[1][2].")
    assert has_substance("Yes [1].")
    assert has_substance("Backups run every 6 hours [1].")
    assert finalize("  [1] ") == prompts.NO_ANSWER
    # A citation to a source that was never given is removed, valid ones stay.
    assert finalize("EOL is 31 January 2027 [3].", n_sources=2) == "EOL is 31 January 2027."
    assert finalize("A [1] and B [2].", n_sources=2) == "A [1] and B [2]."
    assert finalize("[3]", n_sources=2) == prompts.NO_ANSWER
    assert is_abstention("Sorry. " + prompts.NO_ANSWER)


def test_grouped_citations_are_split_and_listed():
    from docchat.chat import finalize, split_grouped_citations

    assert split_grouped_citations("Rate limit exceeded [1, 2].") == "Rate limit exceeded [1][2]."
    assert split_grouped_citations("A [1,3] B [2]") == "A [1][3] B [2]"
    # A grouped marker with a made-up source keeps only the real one.
    assert finalize("Rate limit exceeded [1, 7].", n_sources=2) == "Rate limit exceeded [1]."


def test_demo_mode_is_read_only(make_system, monkeypatch):
    system = make_system()
    system.ingest_path(DOCS)
    monkeypatch.setattr(api, "get_system", lambda: system)
    monkeypatch.setattr(api, "get_settings", lambda: system.settings.model_copy(
        update={"demo_mode": True}))
    client = TestClient(api.app)
    assert client.get("/health").json()["demo_mode"] is True
    upload = client.post("/documents", files=[("files", ("x.md", b"# Hi\nhello"))])
    assert upload.status_code == 403 and "read-only" in upload.json()["detail"]
    assert client.delete("/documents/security_policy.md").status_code == 403
    assert len(client.get("/documents").json()) == 6  # nothing was added or removed


def test_demo_mode_indexes_the_sample_documents_on_start(settings, monkeypatch):
    demo = settings.model_copy(update={"demo_mode": True, "demo_docs": DOCS})
    monkeypatch.setattr(api, "get_settings", lambda: demo)
    system = api.get_system.__wrapped__()  # bypass the cache: build a fresh system
    assert {d["source"] for d in system.store.list_documents()} >= {"pricing_and_plans.md",
                                                                    "api_guide.md"}
