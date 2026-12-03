from docchat.loaders import load_bytes
from docchat.models import Chunk
from docchat.retriever import rrf_fuse


def _chunk(cid: str) -> Chunk:
    return Chunk(id=cid, doc_id="d", source="s", title="t", text=cid, chunk_index=0)


def test_rrf_rewards_agreement():
    a, b, c = _chunk("a"), _chunk("b"), _chunk("c")
    fused = rrf_fuse({"dense": [a, b, c], "sparse": [b, c, a]}, k=60)
    assert fused[0].chunk.id == "b"  # ranked 2nd and 1st beats 1st and 3rd
    top = fused[0]
    assert (top.dense_rank, top.sparse_rank) == (2, 1)


def test_ingest_is_idempotent_and_updates(make_system):
    system = make_system()
    first = system.ingest_upload("notes.md", b"# Notes\n\nThe launch code is ALPHA-7.")
    again = system.ingest_upload("notes.md", b"# Notes\n\nThe launch code is ALPHA-7.")
    assert (first.status, again.status) == ("indexed", "unchanged")
    changed = system.ingest_upload("notes.md", b"# Notes\n\nThe launch code is BRAVO-9.")
    assert changed.status == "updated"
    texts = [h.chunk.text for h in system.retriever.retrieve("launch code", mode="hybrid")]
    assert any("BRAVO-9" in t for t in texts)
    assert not any("ALPHA-7" in t for t in texts)  # stale chunk removed


def test_all_modes_find_keyword_query(system):
    for mode in ("dense", "sparse", "hybrid", "hybrid_rerank"):
        hits = system.retriever.retrieve("error code KB-4291 rate limit", top_k=4, mode=mode)
        assert hits, mode
        assert any("KB-4291" in h.chunk.text for h in hits), mode


def test_source_filter(system):
    hits = system.retriever.retrieve("days", top_k=5, mode="hybrid",
                                      sources=["employee_handbook.md"])
    assert hits and {h.chunk.source for h in hits} == {"employee_handbook.md"}


def test_delete_and_list_documents(system):
    docs = {d["source"] for d in system.store.list_documents()}
    assert {"api_guide.md", "release_notes.html", "pricing_and_plans.md"} <= docs
    from docchat.chunking import doc_id_for

    system.store.delete_document(doc_id_for("api_guide.md"))
    assert "api_guide.md" not in {d["source"] for d in system.store.list_documents()}


def test_pdf_ingestion(make_system):
    pypdf = __import__("pypdf")
    import io

    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    doc = load_bytes("blank.pdf", buf.getvalue())
    assert doc.pages == []  # blank PDF -> nothing to index, no crash
    assert make_system().ingestor.ingest(doc).status == "empty"
