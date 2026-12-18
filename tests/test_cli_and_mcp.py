"""End-to-end checks: the CLI against a fake Ollama server, and the MCP tools."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from secondbrain.cli import main
from secondbrain.config import Settings
from secondbrain.indexer import index_roots
from tests.conftest import FakeEmbedder

_fake = FakeEmbedder()


class FakeOllama(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/embed":
            texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
            reply = {"model": body["model"], "embeddings": [_fake._vec(t) for t in texts]}
        elif self.path == "/api/chat":
            assert "Sources:" in body["messages"][1]["content"]
            reply = {"message": {"role": "assistant", "content": "Plant them after the last frost in May [1]."}}
        else:
            self.send_error(404)
            return
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_ollama(monkeypatch, tmp_path):
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("SB_OLLAMA_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("SB_DB", str(tmp_path / "cli.db"))
    yield
    server.shutdown()


def test_cli_add_ask_status(fake_ollama, notes, capsys):
    main(["add", str(notes)])
    assert "4 added" in capsys.readouterr().out

    main(["index"])
    assert "4 unchanged" in capsys.readouterr().out

    main(["ask", "When do I plant tomatoes?"])
    out = capsys.readouterr().out
    assert "[1]" in out and "Sources:" in out and "garden.md (Garden > Tomatoes)" in out

    main(["status"])
    assert "Files:     4" in capsys.readouterr().out


def test_cli_reports_unreachable_ollama(monkeypatch, tmp_path, notes):
    monkeypatch.setenv("SB_OLLAMA_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("SB_DB", str(tmp_path / "x.db"))
    with pytest.raises(SystemExit, match="ollama serve"):
        main(["add", str(notes)])


def test_mcp_tools(store, embedder, notes):
    from mcp.client import Client

    from secondbrain.mcp_server import build_server

    store.add_root(notes)
    index_roots(store, embedder)
    server = build_server(Settings.from_env(), store, embedder)

    async def run():
        async with Client(server) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            assert names == {"search_notes", "read_note", "list_sources"}
            found = await client.call_tool("search_notes", {"query": "tomatoes frost"})
            assert "garden.md" in found.content[0].text
            note = await client.call_tool("read_note", {"path": str(notes / "manual.pdf")})
            assert "[p. 2]" in note.content[0].text
            denied = await client.call_tool("read_note", {"path": "/etc/passwd"})
            assert denied.is_error

    asyncio.run(run())
