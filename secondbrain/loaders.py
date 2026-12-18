"""Turn supported files into plain text blocks.

Each loader returns a list of Blocks. A Block is a run of text plus an optional
locator (for example "p. 3" for a PDF page) that ends up in citations.
Headings are normalised to Markdown ("# Title") so the chunker can track them.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)


@dataclass
class Block:
    text: str
    locator: str | None = None


class LoaderError(Exception):
    """Raised when a file can't be turned into usable text."""


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_markdown(path: Path) -> list[Block]:
    text = path.read_text(encoding="utf-8", errors="replace")
    # Drop YAML front matter; it is metadata, not content.
    if text.startswith("---\n"):
        end = text.find("\n---", 4)
        if end != -1:
            text = text[end + 4 :]
    return [Block(_clean(text))]


def load_docx(path: Path) -> list[Block]:
    import docx  # python-docx

    document = docx.Document(str(path))
    parts: list[str] = []
    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "").lower() if para.style is not None else ""
        match = re.match(r"heading (\d)", style)
        if match:
            parts.append("#" * int(match.group(1)) + " " + text)
        elif style == "title":
            parts.append("# " + text)
        else:
            parts.append(text)
    for table in document.tables:
        rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
        if rows:
            parts.append("\n".join(rows))
    return [Block(_clean("\n\n".join(parts)))]


def load_html(path: Path) -> list[Block]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "svg", "form"]):
        tag.decompose()
    root = soup.body or soup
    for level in range(1, 7):
        for heading in root.find_all(f"h{level}"):
            heading.replace_with(f"\n\n{'#' * level} {heading.get_text(' ', strip=True)}\n\n")
    for tag in root.find_all(["p", "li", "div", "pre", "tr", "br", "section", "article", "blockquote"]):
        tag.insert_after("\n\n" if tag.name not in ("li", "br", "tr") else "\n")
    title = soup.title.get_text(strip=True) if soup.title else ""
    text = root.get_text()
    if title and not text.lstrip().startswith("#"):
        text = f"# {title}\n\n{text}"
    return [Block(_clean(text))]


def load_pdf(path: Path) -> list[Block]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    blocks = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # pypdf raises a variety of errors on odd files
            log.warning("%s: page %d unreadable (%s)", path, number, exc)
            continue
        text = _clean(text)
        if text:
            blocks.append(Block(text, locator=f"p. {number}"))
    total = sum(len(b.text) for b in blocks)
    if reader.pages and total < 20 * len(reader.pages):
        raise LoaderError("almost no extractable text; probably a scanned PDF that needs OCR")
    return blocks


LOADERS: dict[str, Callable[[Path], list[Block]]] = {
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".txt": load_markdown,
    ".docx": load_docx,
    ".html": load_html,
    ".htm": load_html,
    ".pdf": load_pdf,
}

SUPPORTED_EXTENSIONS = frozenset(LOADERS)


def load(path: Path) -> list[Block]:
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise LoaderError(f"unsupported file type: {path.suffix}")
    return [b for b in loader(path) if b.text]
