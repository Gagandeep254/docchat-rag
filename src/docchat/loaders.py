"""Turn files (PDF, DOCX, Markdown, text, HTML) into plain text with page numbers."""

from __future__ import annotations

import hashlib
import io
import re
from html.parser import HTMLParser
from pathlib import Path

from docchat.models import LoadedDocument

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".markdown", ".txt", ".html", ".htm"}
MAX_FILE_BYTES = 25 * 1024 * 1024


class UnsupportedFileError(ValueError):
    pass


def _clean(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _load_pdf(data: bytes) -> list[tuple[int | None, str]]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = _clean(page.extract_text() or "")
        if text:
            pages.append((i, text))
    return pages


def _load_docx(data: bytes) -> list[tuple[int | None, str]]:
    import docx

    document = docx.Document(io.BytesIO(data))
    lines = []
    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "").lower() if para.style is not None else ""
        if style.startswith("heading"):
            level = int(re.sub(r"\D", "", style) or 1)
            lines.append(f"{'#' * min(level, 6)} {text}")
        else:
            lines.append(text)
    for table in document.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text.strip() for cell in row.cells))
    return [(None, _clean("\n\n".join(lines)))]


class _HTMLText(HTMLParser):
    SKIP = {"script", "style", "noscript", "head"}
    BLOCK = {"p", "div", "br", "li", "tr", "section", "article", "table"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif re.fullmatch(r"h[1-6]", tag):
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag in self.BLOCK or re.fullmatch(r"h[1-6]", tag):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def _load_html(data: bytes) -> list[tuple[int | None, str]]:
    parser = _HTMLText()
    parser.feed(data.decode("utf-8", errors="replace"))
    return [(None, _clean("".join(parser.parts)))]


def _title_from(pages: list[tuple[int | None, str]], fallback: str) -> str:
    for _, text in pages[:1]:
        match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
        if match:
            return match.group(1).strip()
    return fallback


def load_bytes(filename: str, data: bytes) -> LoadedDocument:
    """Parse an uploaded file. Raises UnsupportedFileError for unknown types."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(
            f"{filename}: unsupported type {ext or '(none)'}; "
            f"supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    if len(data) > MAX_FILE_BYTES:
        raise UnsupportedFileError(f"{filename}: larger than {MAX_FILE_BYTES // 2**20} MB")
    if ext == ".pdf":
        pages = _load_pdf(data)
    elif ext == ".docx":
        pages = _load_docx(data)
    elif ext in {".html", ".htm"}:
        pages = _load_html(data)
    else:
        pages = [(None, _clean(data.decode("utf-8", errors="replace")))]
    pages = [(n, t) for n, t in pages if t]
    name = Path(filename).name
    return LoadedDocument(
        source=name,
        title=_title_from(pages, Path(name).stem.replace("_", " ").replace("-", " ").title()),
        pages=pages,
        content_hash=hashlib.sha256(data).hexdigest(),
    )


def load_path(path: Path) -> LoadedDocument:
    return load_bytes(path.name, path.read_bytes())


def iter_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
