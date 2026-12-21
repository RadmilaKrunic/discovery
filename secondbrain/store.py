"""SQLite storage: file metadata, chunks, full-text index (FTS5) and vectors (sqlite-vec)."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import sqlite_vec

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS roots (path TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    sha256 TEXT NOT NULL,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    indexed_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    ord INTEGER NOT NULL,
    heading TEXT NOT NULL,
    locator TEXT,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, heading, tokenize='porter unicode61');
"""


@dataclass
class Hit:
    chunk_id: int
    path: str
    heading: str
    locator: str | None
    text: str
    score: float

    def citation(self) -> str:
        where = ", ".join(x for x in (self.heading, self.locator) if x)
        return f"{self.path} ({where})" if where else self.path


class EmbeddingMismatch(RuntimeError):
    pass


class Store:
    def __init__(self, db_path: Path | str):
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: the MCP server may call tools from worker threads.
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)
        self.db.enable_load_extension(False)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # meta / embedding model --------------------------------------------
    def get_meta(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))

    def ensure_vectors(self, embedder_name: str, dim: int) -> None:
        """Create the vector table on first use; refuse to mix embedding models."""
        current = self.get_meta("embedder")
        if current is None:
            self.db.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0("
                f"embedding float[{int(dim)}] distance_metric=cosine)"
            )
            self.set_meta("embedder", embedder_name)
            self.set_meta("dim", str(dim))
            self.db.commit()
        elif current != embedder_name or int(self.get_meta("dim") or 0) != dim:
            raise EmbeddingMismatch(
                f"This index was built with {current} (dim {self.get_meta('dim')}), "
                f"not {embedder_name} (dim {dim}). Run `sb index --rebuild` to re-embed everything."
            )

    @property
    def description(self) -> str:
        return self.get_meta("description") or ""

    def set_description(self, text: str) -> None:
        self.set_meta("description", text.strip())
        self.db.commit()

    def has_vectors(self) -> bool:
        return self.get_meta("embedder") is not None

    def reset(self) -> None:
        """Drop every chunk, file record and vector (roots are kept)."""
        self.db.execute("DROP TABLE IF EXISTS chunks_vec")
        self.db.execute("DELETE FROM chunks_fts")
        self.db.execute("DELETE FROM chunks")
        self.db.execute("DELETE FROM files")
        self.db.execute("DELETE FROM meta WHERE key IN ('embedder', 'dim')")
        self.db.commit()

    # roots ----------------------------------------------------------------
    def add_root(self, path: Path) -> None:
        self.db.execute("INSERT OR IGNORE INTO roots(path) VALUES (?)", (str(path),))
        self.db.commit()

    def remove_root(self, path: Path) -> int:
        removed = 0
        for file_path in self.file_paths_under(path):
            self.delete_file(file_path)
            removed += 1
        self.db.execute("DELETE FROM roots WHERE path = ?", (str(path),))
        self.db.commit()
        return removed

    def roots(self) -> list[Path]:
        return [Path(r["path"]) for r in self.db.execute("SELECT path FROM roots ORDER BY path")]

    # files ----------------------------------------------------------------
    def file_record(self, path: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM files WHERE path = ?", (path,)).fetchone()

    def file_paths_under(self, root: Path) -> list[str]:
        prefix = str(root).rstrip("/\\")
        rows = self.db.execute("SELECT path FROM files").fetchall()
        return [r["path"] for r in rows if r["path"] == prefix or r["path"].startswith(prefix + "/") or r["path"].startswith(prefix + "\\")]

    def touch_file(self, path: str, mtime: float) -> None:
        self.db.execute("UPDATE files SET mtime = ? WHERE path = ?", (mtime, path))

    def delete_file(self, path: str) -> None:
        row = self.file_record(path)
        if row is None:
            return
        ids = [r["id"] for r in self.db.execute("SELECT id FROM chunks WHERE file_id = ?", (row["id"],))]
        self._delete_chunk_rows(ids)
        self.db.execute("DELETE FROM files WHERE id = ?", (row["id"],))

    def _delete_chunk_rows(self, ids: list[int]) -> None:
        for chunk_id in ids:
            self.db.execute("DELETE FROM chunks_fts WHERE rowid = ?", (chunk_id,))
            if self.has_vectors():
                self.db.execute("DELETE FROM chunks_vec WHERE rowid = ?", (chunk_id,))
        self.db.executemany("DELETE FROM chunks WHERE id = ?", [(i,) for i in ids])

    def replace_file(self, path: str, sha256: str, mtime: float, size: int,
                     chunks: list, vectors: list[list[float]]) -> None:
        """Atomically swap a file's chunks for a new set."""
        with self.db:
            self.delete_file(path)
            cur = self.db.execute(
                "INSERT INTO files(path, sha256, mtime, size) VALUES (?, ?, ?, ?)",
                (path, sha256, mtime, size),
            )
            file_id = cur.lastrowid
            for ord_, (chunk, vector) in enumerate(zip(chunks, vectors)):
                cur = self.db.execute(
                    "INSERT INTO chunks(file_id, ord, heading, locator, text) VALUES (?, ?, ?, ?, ?)",
                    (file_id, ord_, chunk.heading, chunk.locator, chunk.text),
                )
                chunk_id = cur.lastrowid
                self.db.execute(
                    "INSERT INTO chunks_fts(rowid, text, heading) VALUES (?, ?, ?)",
                    (chunk_id, chunk.text, chunk.heading),
                )
                self.db.execute(
                    "INSERT INTO chunks_vec(rowid, embedding) VALUES (?, ?)",
                    (chunk_id, sqlite_vec.serialize_float32(vector)),
                )

    def commit(self) -> None:
        self.db.commit()

    # search ---------------------------------------------------------------
    def keyword_search(self, query: str, k: int) -> list[int]:
        terms = re.findall(r"\w+", query.lower())
        if not terms:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in terms)
        rows = self.db.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
            (fts_query, k),
        )
        return [r["rowid"] for r in rows]

    def vector_search(self, vector: list[float], k: int) -> list[int]:
        if not self.has_vectors():
            return []
        rows = self.db.execute(
            "SELECT rowid FROM chunks_vec WHERE embedding MATCH ? AND k = ? ORDER BY distance",
            (sqlite_vec.serialize_float32(vector), k),
        )
        return [r["rowid"] for r in rows]

    def hits(self, scored: list[tuple[int, float]]) -> list[Hit]:
        out = []
        for chunk_id, score in scored:
            row = self.db.execute(
                "SELECT c.id, f.path, c.heading, c.locator, c.text FROM chunks c "
                "JOIN files f ON f.id = c.file_id WHERE c.id = ?",
                (chunk_id,),
            ).fetchone()
            if row:
                out.append(Hit(row["id"], row["path"], row["heading"], row["locator"], row["text"], score))
        return out

    def stats(self) -> dict:
        return {
            "description": self.description,
            "roots": [str(r) for r in self.roots()],
            "files": self.db.execute("SELECT count(*) FROM files").fetchone()[0],
            "chunks": self.db.execute("SELECT count(*) FROM chunks").fetchone()[0],
            "embedder": self.get_meta("embedder"),
        }
