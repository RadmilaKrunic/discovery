"""Heading-aware chunking.

Paragraphs are packed into chunks of up to `max_chars`. Each chunk remembers
the heading path it sits under (e.g. "Projects > Q3 plan") so results and
citations point to the right section. Consecutive chunks share up to
`overlap_chars` of trailing paragraphs so an idea that spans a boundary is
still retrievable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .loaders import Block

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    text: str
    heading: str
    locator: str | None


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Split a paragraph that is longer than max_chars on sentence boundaries."""
    if len(paragraph) <= max_chars:
        return [paragraph]
    pieces, current = [], ""
    for sentence in _SENTENCE_END.split(paragraph):
        while len(sentence) > max_chars:  # no sentence breaks at all: hard split
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def chunk_blocks(blocks: list[Block], max_chars: int = 3000, overlap_chars: int = 400) -> list[Chunk]:
    chunks: list[Chunk] = []
    headings: list[tuple[int, str]] = []

    for block in blocks:
        buffer: list[str] = []
        size = 0
        buffer_heading = ""

        def flush(keep_overlap: bool) -> None:
            nonlocal buffer, size
            if not buffer:
                return
            chunks.append(Chunk("\n\n".join(buffer), buffer_heading, block.locator))
            if keep_overlap:
                kept: list[str] = []
                kept_size = 0
                for para in reversed(buffer):
                    if kept_size + len(para) > overlap_chars:
                        break
                    kept.insert(0, para)
                    kept_size += len(para) + 2
                buffer, size = kept, kept_size
            else:
                buffer, size = [], 0

        for raw in re.split(r"\n\s*\n", block.text):
            para = raw.strip()
            if not para:
                continue
            match = _HEADING.match(para.splitlines()[0])
            if match:
                # A new section starts a new chunk, without overlap from the last one.
                flush(keep_overlap=False)
                level, title = len(match.group(1)), match.group(2)
                headings = [h for h in headings if h[0] < level] + [(level, title)]
                buffer_heading = " > ".join(t for _, t in headings)
                rest = para.split("\n", 1)[1].strip() if "\n" in para else ""
                if not rest:
                    continue
                para = rest
            if not buffer:
                buffer_heading = " > ".join(t for _, t in headings)
            for piece in _split_long(para, max_chars):
                if buffer and size + len(piece) > max_chars:
                    flush(keep_overlap=True)
                    # Overlap plus a big piece can still overflow: drop the overlap then.
                    if size + len(piece) > max_chars:
                        buffer, size = [], 0
                buffer.append(piece)
                size += len(piece) + 2
        flush(keep_overlap=False)
    return chunks
