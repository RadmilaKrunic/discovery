"""Collections: independent knowledge bases, one SQLite file each.

A collection groups the folders for one purpose ("work", "health", "recipes").
Each has its own index, embedding model and description, so searching one
never returns passages from another, and deleting one is deleting a file.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from .config import Settings
from .store import Store

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class CollectionError(ValueError):
    pass


def validate_name(name: str) -> str:
    name = name.strip().lower()
    if not NAME_RE.match(name):
        raise CollectionError(
            f"Invalid collection name {name!r}: use lowercase letters, digits, '-' or '_' (max 64)."
        )
    return name


def collections_dir(settings: Settings) -> Path:
    return settings.home / "collections"


def db_path(settings: Settings, name: str) -> Path:
    return collections_dir(settings) / f"{validate_name(name)}.db"


def list_names(settings: Settings) -> list[str]:
    folder = collections_dir(settings)
    if not folder.is_dir():
        return []
    return sorted(p.stem for p in folder.glob("*.db") if NAME_RE.match(p.stem))


def exists(settings: Settings, name: str) -> bool:
    return db_path(settings, name).is_file()


def open_store(settings: Settings, name: str, create: bool = False) -> Store:
    path = db_path(settings, name)
    if not path.is_file() and not create:
        known = ", ".join(list_names(settings)) or "none yet"
        raise CollectionError(
            f"No collection named {name!r} (existing: {known}). "
            f"Create it with: sb -c {name} add <folder>"
        )
    return Store(path)


def drop(settings: Settings, name: str) -> None:
    path = db_path(settings, name)
    if not path.is_file():
        raise CollectionError(f"No collection named {name!r}")
    for suffix in ("", "-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)


def migrate_legacy(settings: Settings) -> str | None:
    """v0.1 kept one index at ~/.secondbrain/brain.db; it becomes the 'default' collection."""
    legacy = settings.home / "brain.db"
    target = db_path(settings, "default")
    if not legacy.is_file() or target.exists():
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        source = Path(f"{legacy}{suffix}")
        if source.exists():
            shutil.move(str(source), f"{target}{suffix}")
    return "default"
