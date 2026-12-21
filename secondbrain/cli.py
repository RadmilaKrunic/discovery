"""Command line interface: `sb add`, `sb ask`, `sb collections`, ...

Every command works on one collection, chosen with -c/--collection
(or SB_COLLECTION), "default" if neither is given.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from . import collections, ollama
from .answer import answer
from .collections import CollectionError
from .config import Settings
from .indexer import index_roots
from .search import hybrid_search
from .store import EmbeddingMismatch, Store


def _embedder(settings: Settings) -> ollama.OllamaEmbedder:
    return ollama.OllamaEmbedder(settings.ollama_url, settings.embed_model, settings.embed_batch)


def _name(settings: Settings, args) -> str:
    return collections.validate_name(getattr(args, "collection", None) or settings.collection)


def _targets(settings: Settings, args) -> list[str]:
    """Collections a maintenance command acts on: the one given, else all of them."""
    if getattr(args, "collection", None):
        return [_name(settings, args)]
    return collections.list_names(settings)


def _index(store: Store, settings: Settings, roots=None, label: str = "") -> None:
    stats = index_roots(store, _embedder(settings), roots, settings.chunk_chars, settings.overlap_chars)
    print(f"{label}{stats.summary()}")
    for path, reason in stats.failed.items():
        print(f"  skipped {path}: {reason}")


class _Open:
    """Context manager: open a collection's store and always close it."""

    def __init__(self, settings: Settings, name: str, create: bool = False):
        self.store = collections.open_store(settings, name, create)

    def __enter__(self) -> Store:
        return self.store

    def __exit__(self, *exc) -> None:
        self.store.close()


# collection management -----------------------------------------------------
def cmd_create(settings: Settings, args) -> None:
    name = collections.validate_name(args.name)
    is_new = not collections.exists(settings, name)
    with _Open(settings, name, create=True) as store:
        if args.description is not None:
            store.set_description(args.description)
    print(f"{'Created' if is_new else 'Updated'} collection {name}")


def cmd_collections(settings: Settings, args) -> None:
    names = collections.list_names(settings)
    if args.json:
        out = []
        for name in names:
            with _Open(settings, name) as store:
                out.append({"name": name, **store.stats()})
        print(json.dumps(out, indent=2))
        return
    if not names:
        print("No collections yet. Start one with: sb -c <name> add <folder>")
    for name in names:
        with _Open(settings, name) as store:
            stats = store.stats()
        marker = "*" if name == settings.collection else " "
        print(f"{marker} {name:<16} {stats['files']:>5} files  {stats['description']}")
        for root in stats["roots"]:
            print(f"    {root}")


def cmd_drop(settings: Settings, args) -> None:
    name = collections.validate_name(args.name)
    if not collections.exists(settings, name):
        sys.exit(f"No collection named {name!r}")
    if not args.yes:
        reply = input(f"Delete the index for collection {name!r}? Your files are not touched. [y/N] ")
        if reply.strip().lower() not in ("y", "yes"):
            print("Cancelled.")
            return
    collections.drop(settings, name)
    print(f"Dropped collection {name}")


# folder and index commands -------------------------------------------------
def cmd_add(settings: Settings, args) -> None:
    name = _name(settings, args)
    paths = []
    for folder in args.folders:
        path = Path(folder).expanduser().resolve()
        if not path.is_dir():
            sys.exit(f"Not a folder: {folder}")
        paths.append(path)
    with _Open(settings, name, create=True) as store:
        for path in paths:
            store.add_root(path)
            print(f"Added {path} to {name}")
        if not args.no_index:
            _index(store, settings, paths)


def cmd_remove(settings: Settings, args) -> None:
    name = _name(settings, args)
    path = Path(args.folder).expanduser().resolve()
    with _Open(settings, name) as store:
        removed = store.remove_root(path)
    print(f"Removed {path} from {name} ({removed} files dropped from the index)")


def cmd_index(settings: Settings, args) -> None:
    targets = _targets(settings, args)
    if not targets:
        print("No collections yet. Start one with: sb -c <name> add <folder>")
    for name in targets:
        with _Open(settings, name) as store:
            if args.rebuild:
                store.reset()
                print(f"{name}: index cleared; re-embedding everything.")
            _index(store, settings, label=f"{name}: ")


def cmd_watch(settings: Settings, args) -> None:
    scope = ", ".join(_targets(settings, args)) if getattr(args, "collection", None) else "all collections"
    print(f"Re-indexing {scope} every {args.interval}s. Ctrl+C to stop.")
    try:
        while True:
            for name in _targets(settings, args):  # re-read: picks up new collections
                with _Open(settings, name) as store:
                    stats = index_roots(store, _embedder(settings), None, settings.chunk_chars, settings.overlap_chars)
                if stats.added or stats.updated or stats.removed or stats.failed:
                    print(time.strftime("%H:%M:%S"), f"{name}:", stats.summary(), flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


# query commands ------------------------------------------------------------
def cmd_search(settings: Settings, args) -> None:
    with _Open(settings, _name(settings, args)) as store:
        hits = hybrid_search(store, _embedder(settings), args.query, args.k)
    if args.json:
        print(json.dumps([h.__dict__ for h in hits], indent=2))
        return
    for i, hit in enumerate(hits, start=1):
        snippet = " ".join(hit.text.split())[:240]
        print(f"[{i}] {hit.citation()}\n    {snippet}\n")
    if not hits:
        print("No matches.")


def cmd_ask(settings: Settings, args) -> None:
    with _Open(settings, _name(settings, args)) as store:
        hits = hybrid_search(store, _embedder(settings), args.question, args.k)
        purpose = store.description
    result = answer(
        args.question,
        hits,
        lambda messages: ollama.chat(settings.ollama_url, settings.chat_model, messages),
        purpose,
    )
    print(result.text)
    if result.sources:
        print("\nSources:")
        for i, hit in enumerate(result.sources, start=1):
            print(f"  [{i}] {hit.citation()}")


def cmd_status(settings: Settings, args) -> None:
    name = _name(settings, args)
    with _Open(settings, name) as store:
        stats = store.stats()
    print(f"Collection: {name}" + (f"  ({stats['description']})" if stats["description"] else ""))
    print(f"Database:   {collections.db_path(settings, name)}")
    print(f"Embedder:   {stats['embedder'] or '(nothing indexed yet)'}")
    print(f"Chat:       ollama:{settings.chat_model}")
    print(f"Files:      {stats['files']}   Chunks: {stats['chunks']}")
    print("Folders:")
    for root in stats["roots"] or [f"(none, add one with: sb -c {name} add <folder>)"]:
        print(f"  {root}")


def cmd_mcp(settings: Settings, args) -> None:
    from .mcp_server import main as mcp_main

    pinned = getattr(args, "collection", None)
    mcp_main(collections.validate_name(pinned) if pinned else None)


def build_parser() -> argparse.ArgumentParser:
    # -c works before or after the command: `sb -c work ask ...` or `sb ask -c work ...`.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-c", "--collection", default=argparse.SUPPRESS,
                        help="collection to use (default: $SB_COLLECTION or 'default')")

    parser = argparse.ArgumentParser(prog="sb", description="Local second brain over your folders.")
    parser.add_argument("-v", "--verbose", action="store_true", help="log every indexed file")
    parser.add_argument("-c", "--collection", help="collection to use (default: $SB_COLLECTION or 'default')")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name: str, func, help: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help, parents=[common])
        p.set_defaults(func=func)
        return p

    p = command("create", cmd_create, "create a collection, or update its description")
    p.add_argument("name")
    p.add_argument("-d", "--description", help="what this collection is for (shown to the models)")

    p = command("collections", cmd_collections, "list collections")
    p.add_argument("--json", action="store_true")

    p = command("drop", cmd_drop, "delete a collection's index (your files are untouched)")
    p.add_argument("name")
    p.add_argument("--yes", action="store_true", help="don't ask for confirmation")

    p = command("add", cmd_add, "add folders to a collection and index them")
    p.add_argument("folders", nargs="+")
    p.add_argument("--no-index", action="store_true", help="only register the folders")

    p = command("remove", cmd_remove, "stop indexing a folder and drop its files")
    p.add_argument("folder")

    p = command("index", cmd_index, "re-index changed files (all collections unless -c is given)")
    p.add_argument("--rebuild", action="store_true", help="drop everything and re-embed (after changing model)")

    p = command("watch", cmd_watch, "keep re-indexing on an interval (all collections unless -c is given)")
    p.add_argument("--interval", type=int, default=60, help="seconds between scans (default 60)")

    p = command("search", cmd_search, "show the best matching passages")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--json", action="store_true")

    p = command("ask", cmd_ask, "answer a question with citations")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=6)

    command("status", cmd_status, "show a collection's folders and index size")
    command("mcp", cmd_mcp, "run as an MCP server over stdio (-c pins it to one collection)")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    settings = Settings.from_env()
    migrated = collections.migrate_legacy(settings)
    if migrated:
        print(f"Moved your existing index into the '{migrated}' collection.", file=sys.stderr)
    try:
        args.func(settings, args)
    except (ollama.OllamaError, EmbeddingMismatch, CollectionError) as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
