"""Settings, read from environment variables with sensible local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    home: Path
    collection: str
    ollama_url: str
    embed_model: str
    chat_model: str
    chunk_chars: int
    overlap_chars: int
    embed_batch: int

    @classmethod
    def from_env(cls) -> "Settings":
        home = Path(_env("SB_HOME", str(Path.home() / ".secondbrain"))).expanduser()
        return cls(
            home=home,
            collection=_env("SB_COLLECTION", "default"),
            ollama_url=_env("SB_OLLAMA_URL", "http://localhost:11434").rstrip("/"),
            embed_model=_env("SB_EMBED_MODEL", "nomic-embed-text"),
            chat_model=_env("SB_CHAT_MODEL", "llama3.2"),
            # ~3000 chars is roughly 750 tokens of English prose.
            chunk_chars=int(_env("SB_CHUNK_CHARS", "3000")),
            overlap_chars=int(_env("SB_OVERLAP_CHARS", "400")),
            embed_batch=int(_env("SB_EMBED_BATCH", "32")),
        )
