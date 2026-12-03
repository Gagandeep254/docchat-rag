import io

import pytest

from docchat.chunking import chunk_document, split_text
from docchat.loaders import UnsupportedFileError, load_bytes, load_path
from tests.conftest import DOCS


def test_split_covers_text_and_respects_size():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(30))
    chunks = split_text(text, chunk_size=300, chunk_overlap=60)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for _, c in chunks)
    # offsets are exact
    for start, body in chunks:
        assert text[start:start + len(body)] == body
    # every paragraph survives somewhere
    for i in range(30):
        assert any(f"Paragraph {i}." in c for _, c in chunks)


def test_split_overlap_shares_text():
    text = " ".join(f"Sentence number {i} is here." for i in range(80))
    chunks = split_text(text, chunk_size=200, chunk_overlap=60)
    a, b = chunks[0][1], chunks[1][1]
    assert a[-20:].split()[-1] in b  # tail of one chunk reappears in the next


def test_split_hard_cuts_unbroken_text():
    chunks = split_text("x" * 1000, chunk_size=300, chunk_overlap=0)
    assert [len(c) for _, c in chunks] == [300, 300, 300, 100]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=100, chunk_overlap=100)


def test_markdown_sections_and_stable_ids():
    doc = load_path(DOCS / "security_policy.md")
    chunks = chunk_document(doc, 600, 100)
    assert doc.title == "Kestrelbase Security and Data Protection Policy"
    backup = next(c for c in chunks if "backed up every 6 hours" in c.text)
    assert backup.section == "Backups and recovery"
    assert "Backups and recovery" in backup.embedding_text()
    again = chunk_document(load_path(DOCS / "security_policy.md"), 600, 100)
    assert [c.id for c in chunks] == [c.id for c in again]


def test_html_loader_strips_scripts_and_keeps_headings():
    doc = load_path(DOCS / "release_notes.html")
    text = doc.pages[0][1]
    assert "analytics" not in text and "font-family" not in text
    assert "## Version 4.2" in text
    assert doc.title == "Kestrelbase Release Notes"


def test_docx_loader_converts_headings():
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_heading("Leave Policy", level=1)
    d.add_paragraph("Employees get 25 days.")
    buf = io.BytesIO()
    d.save(buf)
    doc = load_bytes("policy.docx", buf.getvalue())
    assert "# Leave Policy" in doc.pages[0][1]
    assert doc.title == "Leave Policy"


def test_rejects_unknown_extension():
    with pytest.raises(UnsupportedFileError):
        load_bytes("malware.exe", b"MZ")
