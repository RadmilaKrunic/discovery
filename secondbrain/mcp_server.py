"""MCP server: lets Claude Desktop / Claude Code search and read your notes.

The model you talk to in Claude does the answering, so this server only needs
the local embedding model, not the local chat model. Note that whatever
Claude reads through these tools is sent to Claude, so files are no longer
fully local once you use this path.
"""

from __future__ import annotations

from pathlib import Path

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer
    from mcp.server.fastmcp.exceptions import ToolError

from .config import Settings
from .loaders import load
from .ollama import OllamaEmbedder
from .search import hybrid_search
from .store import Store

MAX_READ_CHARS = 60_000


def _resolve_inside_roots(store: Store, path: str) -> Path:
    """Only files inside indexed folders may be read."""
    target = Path(path).expanduser().resolve()
    for root in store.roots():
        if target == root or root in target.parents:
            return target
    raise ValueError(f"{path} is not inside an indexed folder")


def build_server(settings: Settings | None = None, store: Store | None = None, embedder=None) -> MCPServer:
    settings = settings or Settings.from_env()
    store = store or Store(settings.db_path)
    embedder = embedder or OllamaEmbedder(settings.ollama_url, settings.embed_model, settings.embed_batch)

    server = MCPServer(
        "second-brain",
        instructions=(
            "Search the user's personal notes and documents. Use search_notes first, then "
            "read_note for full context. Always cite the file path (and section/page) you used."
        ),
    )

    @server.tool()
    def search_notes(query: str, k: int = 8) -> list[dict]:
        """Hybrid keyword + semantic search over the user's indexed notes.
        Returns passages with their file path, section heading and page."""
        hits = hybrid_search(store, embedder, query, max(1, min(k, 25)))
        return [
            {"path": h.path, "section": h.heading, "page": h.locator, "text": h.text, "score": round(h.score, 4)}
            for h in hits
        ]

    @server.tool()
    def read_note(path: str) -> str:
        """Read the full text of one indexed file (as returned by search_notes)."""
        try:
            target = _resolve_inside_roots(store, path)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        if not target.is_file():
            raise ToolError(f"{path} does not exist")
        text = "\n\n".join(
            f"[{b.locator}]\n{b.text}" if b.locator else b.text for b in load(target)
        )
        if len(text) > MAX_READ_CHARS:
            text = text[:MAX_READ_CHARS] + "\n\n[truncated]"
        return text

    @server.tool()
    def list_sources() -> dict:
        """List the indexed folders and how many files and chunks they hold."""
        return store.stats()

    return server


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()
