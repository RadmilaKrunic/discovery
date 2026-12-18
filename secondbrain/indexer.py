"""Walk the indexed folders and keep the store in sync with them.

Only files whose content hash changed are re-chunked and re-embedded, and
files that disappeared from disk are dropped from the index.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from .chunker import chunk_blocks
from .loaders import SUPPORTED_EXTENSIONS, LoaderError, load
from .ollama import Embedder, OllamaError
from .store import EmbeddingMismatch, Store

log = logging.getLogger(__name__)

SKIP_DIRS = {".git", ".obsidian", ".trash", "node_modules", "__pycache__", ".venv", "venv"}


@dataclass
class IndexStats:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    chunks: int = 0
    failed: dict[str, str] = field(default_factory=dict)

    def summary(self) -> str:
        text = (
            f"{self.added} added, {self.updated} updated, {self.unchanged} unchanged, "
            f"{self.removed} removed, {self.chunks} chunks embedded"
        )
        if self.failed:
            text += f", {len(self.failed)} skipped"
        return text


def iter_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            if name.startswith((".", "~$")):  # hidden files and Office lock files
                continue
            path = Path(dirpath) / name
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                yield path


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def index_roots(store: Store, embedder: Embedder, roots: list[Path] | None = None,
                chunk_chars: int = 3000, overlap_chars: int = 400) -> IndexStats:
    stats = IndexStats()
    roots = roots if roots is not None else store.roots()
    for root in roots:
        seen: set[str] = set()
        if not root.is_dir():
            log.warning("Folder not found, skipping: %s", root)
            continue
        for path in iter_files(root):
            key = str(path)
            seen.add(key)
            try:
                _index_file(store, embedder, path, stats, chunk_chars, overlap_chars)
            except LoaderError as exc:
                stats.failed[key] = str(exc)
                store.delete_file(key)
                log.warning("Skipped %s: %s", path, exc)
            except (OllamaError, EmbeddingMismatch):
                raise  # environment problems: stop instead of skipping every file
            except Exception as exc:  # one bad file must not stop the run
                stats.failed[key] = f"{exc.__class__.__name__}: {exc}"
                log.warning("Skipped %s: %s", path, exc)
        for stale in set(store.file_paths_under(root)) - seen:
            store.delete_file(stale)
            stats.removed += 1
        store.commit()
    return stats


def _index_file(store: Store, embedder: Embedder, path: Path, stats: IndexStats,
                chunk_chars: int, overlap_chars: int) -> None:
    key = str(path)
    st = path.stat()
    record = store.file_record(key)
    # Fast path: same size and mtime means unchanged, no need to hash.
    if record and record["size"] == st.st_size and record["mtime"] == st.st_mtime:
        stats.unchanged += 1
        return
    digest = sha256_of(path)
    if record and record["sha256"] == digest:
        store.touch_file(key, st.st_mtime)
        stats.unchanged += 1
        return

    chunks = chunk_blocks(load(path), chunk_chars, overlap_chars)
    if not chunks:
        raise LoaderError("no text found")
    title = path.stem
    # Give the embedding model the file title and section as context.
    texts = [f"{title} > {c.heading}\n\n{c.text}" if c.heading else f"{title}\n\n{c.text}" for c in chunks]
    vectors = embedder.embed_documents(texts)
    store.ensure_vectors(embedder.name, len(vectors[0]))
    store.replace_file(key, digest, st.st_mtime, st.st_size, chunks, vectors)
    stats.chunks += len(chunks)
    if record:
        stats.updated += 1
    else:
        stats.added += 1
    log.info("Indexed %s (%d chunks)", path, len(chunks))
