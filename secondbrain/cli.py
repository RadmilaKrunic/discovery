"""Command line interface: `sb add`, `sb index`, `sb ask`, ..."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from . import ollama
from .answer import answer
from .config import Settings
from .indexer import index_roots
from .search import hybrid_search
from .store import EmbeddingMismatch, Store


def _embedder(settings: Settings) -> ollama.OllamaEmbedder:
    return ollama.OllamaEmbedder(settings.ollama_url, settings.embed_model, settings.embed_batch)


def _index(store: Store, settings: Settings, roots=None) -> None:
    stats = index_roots(store, _embedder(settings), roots, settings.chunk_chars, settings.overlap_chars)
    print(stats.summary())
    for path, reason in stats.failed.items():
        print(f"  skipped {path}: {reason}")


def cmd_add(store: Store, settings: Settings, args) -> None:
    roots = []
    for folder in args.folders:
        path = Path(folder).expanduser().resolve()
        if not path.is_dir():
            sys.exit(f"Not a folder: {folder}")
        store.add_root(path)
        roots.append(path)
        print(f"Added {path}")
    if not args.no_index:
        _index(store, settings, roots)


def cmd_remove(store: Store, settings: Settings, args) -> None:
    path = Path(args.folder).expanduser().resolve()
    removed = store.remove_root(path)
    print(f"Removed {path} ({removed} files dropped from the index)")


def cmd_index(store: Store, settings: Settings, args) -> None:
    if args.rebuild:
        store.reset()
        print("Index cleared; re-embedding everything.")
    _index(store, settings)


def cmd_watch(store: Store, settings: Settings, args) -> None:
    print(f"Re-indexing every {args.interval}s. Ctrl+C to stop.")
    try:
        while True:
            stats = index_roots(store, _embedder(settings), None, settings.chunk_chars, settings.overlap_chars)
            if stats.added or stats.updated or stats.removed or stats.failed:
                print(time.strftime("%H:%M:%S"), stats.summary(), flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


def cmd_search(store: Store, settings: Settings, args) -> None:
    hits = hybrid_search(store, _embedder(settings), args.query, args.k)
    if args.json:
        print(json.dumps([h.__dict__ for h in hits], indent=2))
        return
    for i, hit in enumerate(hits, start=1):
        snippet = " ".join(hit.text.split())[:240]
        print(f"[{i}] {hit.citation()}\n    {snippet}\n")
    if not hits:
        print("No matches.")


def cmd_ask(store: Store, settings: Settings, args) -> None:
    hits = hybrid_search(store, _embedder(settings), args.question, args.k)
    result = answer(
        args.question, hits, lambda messages: ollama.chat(settings.ollama_url, settings.chat_model, messages)
    )
    print(result.text)
    if result.sources:
        print("\nSources:")
        for i, hit in enumerate(result.sources, start=1):
            print(f"  [{i}] {hit.citation()}")


def cmd_status(store: Store, settings: Settings, args) -> None:
    stats = store.stats()
    print(f"Database:  {settings.db_path}")
    print(f"Embedder:  {stats['embedder'] or '(nothing indexed yet)'}")
    print(f"Chat:      ollama:{settings.chat_model}")
    print(f"Files:     {stats['files']}   Chunks: {stats['chunks']}")
    print("Folders:")
    for root in stats["roots"] or ["(none, add one with: sb add <folder>)"]:
        print(f"  {root}")


def cmd_mcp(store: Store, settings: Settings, args) -> None:
    store.close()
    from .mcp_server import main as mcp_main

    mcp_main()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sb", description="Local second brain over your folders.")
    parser.add_argument("-v", "--verbose", action="store_true", help="log every indexed file")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("add", help="add folders to the index and index them")
    p.add_argument("folders", nargs="+")
    p.add_argument("--no-index", action="store_true", help="only register the folders")
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("remove", help="stop indexing a folder and drop its files")
    p.add_argument("folder")
    p.set_defaults(func=cmd_remove)

    p = sub.add_parser("index", help="re-index changed files in all folders")
    p.add_argument("--rebuild", action="store_true", help="drop everything and re-embed (after changing model)")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("watch", help="keep re-indexing on an interval")
    p.add_argument("--interval", type=int, default=60, help="seconds between scans (default 60)")
    p.set_defaults(func=cmd_watch)

    p = sub.add_parser("search", help="show the best matching passages")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("ask", help="answer a question with citations")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=6)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("status", help="show folders and index size")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("mcp", help="run as an MCP server over stdio (for Claude Desktop / Claude Code)")
    p.set_defaults(func=cmd_mcp)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    settings = Settings.from_env()
    store = Store(settings.db_path)
    try:
        args.func(store, settings, args)
    except (ollama.OllamaError, EmbeddingMismatch) as exc:
        sys.exit(f"Error: {exc}")
    finally:
        try:
            store.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
