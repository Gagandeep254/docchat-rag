"""Structure-aware recursive chunking with overlap.

Text is split on the strongest boundary available (Markdown heading, blank
line, line, sentence, word) until every piece fits, then neighbouring pieces
are greedily merged back up to ``chunk_size`` characters. Consecutive chunks
share up to ``chunk_overlap`` characters so facts on a boundary are not lost.
Character offsets are preserved exactly, and each chunk records the Markdown
section it belongs to.
"""

from __future__ import annotations

import re
import uuid

from docchat.models import Chunk, LoadedDocument

# Boundaries from strongest to weakest. Pieces are cut at match.end(), so
# separators stay attached to the preceding piece (headings start a piece).
SEPARATORS = [
    re.compile(r"(?=\n#{1,6} )"),
    re.compile(r"\n\s*\n"),
    re.compile(r"\n"),
    re.compile(r"(?<=[.!?])\s+"),
    re.compile(r" "),
]
HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
NAMESPACE = uuid.UUID("6f0c1c6e-2d55-4b8e-9a43-3c1f0b2a7d10")


def doc_id_for(source: str) -> str:
    return str(uuid.uuid5(NAMESPACE, source))


def _split(text: str, offset: int, level: int, size: int) -> list[tuple[int, str]]:
    if len(text) <= size:
        return [(offset, text)]
    if level >= len(SEPARATORS):
        return [(offset + i, text[i:i + size]) for i in range(0, len(text), size)]
    cuts = sorted({m.end() for m in SEPARATORS[level].finditer(text)} - {0, len(text)})
    if not cuts:
        return _split(text, offset, level + 1, size)
    out: list[tuple[int, str]] = []
    bounds = [0, *cuts, len(text)]
    for a, b in zip(bounds, bounds[1:], strict=False):
        out.extend(_split(text[a:b], offset + a, level + 1, size))
    return out


def split_text(text: str, chunk_size: int = 900, chunk_overlap: int = 150
               ) -> list[tuple[int, str]]:
    """Return ``(start_offset, chunk_text)`` pairs covering ``text``."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    pieces = _split(text, 0, 0, chunk_size)
    chunks: list[tuple[int, str]] = []
    current: list[tuple[int, str]] = []
    length = 0

    def emit() -> None:
        body = "".join(p for _, p in current)
        stripped = body.strip()
        if stripped:
            lead = len(body) - len(body.lstrip())
            chunks.append((current[0][0] + lead, stripped))

    for off, piece in pieces:
        if current and length + len(piece) > chunk_size:
            emit()
            tail: list[tuple[int, str]] = []
            kept = 0
            for item in reversed(current):
                if kept + len(item[1]) > chunk_overlap:
                    break
                tail.insert(0, item)
                kept += len(item[1])
            current, length = tail, kept
        current.append((off, piece))
        length += len(piece)
    if current:
        emit()
    # Drop a chunk whose span lies entirely inside the previous chunk's span
    # (happens when only overlap text was left over).
    deduped: list[tuple[int, str]] = []
    for start, body in chunks:
        if deduped and start + len(body) <= deduped[-1][0] + len(deduped[-1][1]):
            continue
        deduped.append((start, body))
    return deduped


def _section_at(headings: list[tuple[int, str]], start: int, body: str) -> str | None:
    # A heading at the very start of the chunk names it; otherwise the latest
    # heading before the chunk does.
    section = None
    for pos, title in headings:
        if pos <= start + min(len(body) // 3, 120):
            section = title
        else:
            break
    return section


def chunk_document(doc: LoadedDocument, chunk_size: int = 900, chunk_overlap: int = 150
                   ) -> list[Chunk]:
    doc_id = doc_id_for(doc.source)
    chunks: list[Chunk] = []
    for page, text in doc.pages:
        headings = [(m.start(), m.group(1)) for m in HEADING_RE.finditer(text)]
        for start, body in split_text(text, chunk_size, chunk_overlap):
            index = len(chunks)
            section = _section_at(headings, start, body)
            if section == doc.title:
                section = None
            chunks.append(Chunk(
                id=str(uuid.uuid5(NAMESPACE, f"{doc_id}:{index}")),
                doc_id=doc_id, source=doc.source, title=doc.title, text=body,
                chunk_index=index, page=page, section=section, start_char=start,
            ))
    return chunks
