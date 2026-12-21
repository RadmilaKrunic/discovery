"""MCP server: lets Claude Desktop / Claude Code search and read your notes.

Run it two ways:
- `sb mcp` serves every collection; each tool takes a `collection` argument
  and `list_collections` tells Claude what each one is for.
- `sb -c work mcp` is pinned to one collection; Claude can't see the others.
  Register one server per collection to keep contexts fully apart.

The model you talk to in Claude does the answering, so this server only needs
the local embedding model. Whatever Claude reads through these tools is sent
to Claude, so those passages are no longer fully local.
"""

from __future__ import annotations

from pathlib import Path

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer
    from mcp.server.fastmcp.exceptions import ToolError

from . import collections
from .collections import CollectionError
from .config import Settings
from .loaders import load
from .ollama import OllamaEmbedder
from .search import hybrid_search
from .store import Store

MAX_READ_CHARS = 60_000


def _resolve_inside_roots(store: Store, path: str) -> Path:
    """Only files inside the collection's folders may be read."""
    target = Path(path).expanduser().resolve()
    for root in store.roots():
        if target == root or root in target.parents:
            return target
    raise ValueError(f"{path} is not inside a folder of this collection")


def build_server(settings: Settings | None = None, pinned: str | None = None, embedder=None) -> MCPServer:
    settings = settings or Settings.from_env()
    embedder = embedder or OllamaEmbedder(settings.ollama_url, settings.embed_model, settings.embed_batch)
    stores: dict[str, Store] = {}

    def store_for(collection: str | None) -> Store:
        if pinned:
            if collection and collections.validate_name(collection) != pinned:
                raise ToolError(f"This server only serves the {pinned!r} collection")
            name = pinned
        elif collection:
            name = collections.validate_name(collection)
        else:
            names = collections.list_names(settings)
            if len(names) != 1:
                raise ToolError(
                    "Pass `collection`. Available: " + (", ".join(names) or "none") +
                    ". Call list_collections to see what each one is for."
                )
            name = names[0]
        if name not in stores:
            try:
                stores[name] = collections.open_store(settings, name)
            except CollectionError as exc:
                raise ToolError(str(exc)) from exc
        return stores[name]

    if pinned:
        about = store_for(None).description
        instructions = (
            f"Search the user's '{pinned}' notes" + (f" ({about})" if about else "") + ". "
            "Use search_notes first, then read_note for full context. "
            "Always cite the file path (and section/page) you used."
        )
    else:
        instructions = (
            "Search the user's personal notes. They are split into independent collections, one per purpose. "
            "Call list_collections first and search only the collection that fits the question. "
            "Use search_notes, then read_note for full context. Always cite the file path (and section/page) you used."
        )

    server = MCPServer(f"second-brain-{pinned}" if pinned else "second-brain", instructions=instructions)

    @server.tool()
    def list_collections() -> list[dict]:
        """List the user's collections: name, what each is for, folders and size."""
        names = [pinned] if pinned else collections.list_names(settings)
        out = []
        for name in names:
            stats = store_for(name).stats()
            out.append({"name": name, "description": stats["description"], "folders": stats["roots"],
                        "files": stats["files"]})
        return out

    @server.tool()
    def search_notes(query: str, collection: str | None = None, k: int = 8) -> list[dict]:
        """Hybrid keyword + semantic search inside one collection.
        Returns passages with their file path, section heading and page."""
        hits = hybrid_search(store_for(collection), embedder, query, max(1, min(k, 25)))
        return [
            {"path": h.path, "section": h.heading, "page": h.locator, "text": h.text, "score": round(h.score, 4)}
            for h in hits
        ]

    @server.tool()
    def read_note(path: str, collection: str | None = None) -> str:
        """Read the full text of one file from a collection (as returned by search_notes)."""
        try:
            target = _resolve_inside_roots(store_for(collection), path)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        if not target.is_file():
            raise ToolError(f"{path} does not exist")
        text = "\n\n".join(f"[{b.locator}]\n{b.text}" if b.locator else b.text for b in load(target))
        if len(text) > MAX_READ_CHARS:
            text = text[:MAX_READ_CHARS] + "\n\n[truncated]"
        return text

    return server


def main(pinned: str | None = None) -> None:
    build_server(pinned=pinned).run()
