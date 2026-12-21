"""End-to-end checks: the CLI against a fake Ollama server, collections, and the MCP tools."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from secondbrain import collections
from secondbrain.cli import main
from secondbrain.config import Settings
from tests.conftest import FakeEmbedder

_fake = FakeEmbedder()
_chat_requests: list[dict] = []


class FakeOllama(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/embed":
            texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
            reply = {"model": body["model"], "embeddings": [_fake._vec(t) for t in texts]}
        elif self.path == "/api/chat":
            _chat_requests.append(body)
            reply = {"message": {"role": "assistant", "content": "From your notes [1]."}}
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
def home(monkeypatch, tmp_path):
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("SB_OLLAMA_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("SB_HOME", str(tmp_path / "sbhome"))
    monkeypatch.delenv("SB_COLLECTION", raising=False)
    _chat_requests.clear()
    yield tmp_path / "sbhome"
    server.shutdown()


@pytest.fixture
def two_folders(tmp_path):
    work = tmp_path / "work"
    home_notes = tmp_path / "personal"
    work.mkdir()
    home_notes.mkdir()
    (work / "billing.md").write_text("# Billing\n\nThe billing dashboard launches in September.")
    (work / "standup.md").write_text("# Standup\n\nDeploys happen on Tuesdays.")
    (home_notes / "garden.md").write_text("# Garden\n\nPlant tomatoes after the last frost in May.")
    return work, home_notes


def test_cli_default_collection(home, notes, capsys):
    main(["add", str(notes)])
    assert "4 added" in capsys.readouterr().out
    assert (home / "collections" / "default.db").is_file()

    main(["index"])
    assert "4 unchanged" in capsys.readouterr().out

    main(["ask", "When do I plant tomatoes?"])
    out = capsys.readouterr().out
    assert "Sources:" in out and "garden.md (Garden > Tomatoes)" in out

    main(["status"])
    assert "Files:      4" in capsys.readouterr().out


def test_collections_are_independent(home, two_folders, capsys):
    work, personal = two_folders
    main(["create", "work", "-d", "Client projects and team process"])
    main(["-c", "work", "add", str(work)])
    main(["add", "-c", "personal", str(personal)])  # -c after the command works too
    capsys.readouterr()

    main(["-c", "personal", "search", "billing dashboard tomatoes", "--json"])
    paths = [h["path"] for h in json.loads(capsys.readouterr().out)]
    assert paths and all("personal" in p for p in paths)

    main(["-c", "work", "search", "billing dashboard tomatoes", "--json"])
    paths = [h["path"] for h in json.loads(capsys.readouterr().out)]
    assert paths and all("work" in p for p in paths)

    # The collection's purpose reaches the answering model.
    main(["-c", "work", "ask", "When does billing launch?"])
    assert "Client projects and team process" in _chat_requests[-1]["messages"][0]["content"]

    main(["collections"])
    listing = capsys.readouterr().out
    assert "work" in listing and "personal" in listing and "Client projects" in listing

    # Re-index without -c touches every collection.
    main(["index"])
    out = capsys.readouterr().out
    assert "personal: 0 added" in out and "work: 0 added" in out


def test_unknown_collection_is_an_error(home, capsys):
    with pytest.raises(SystemExit, match="No collection named 'nope'"):
        main(["-c", "nope", "search", "x"])


def test_invalid_collection_name(home):
    with pytest.raises(SystemExit, match="Invalid collection name"):
        main(["-c", "../etc", "status"])


def test_drop_collection(home, two_folders, capsys):
    work, _ = two_folders
    main(["-c", "work", "add", str(work)])
    main(["drop", "work", "--yes"])
    assert not (home / "collections" / "work.db").exists()
    assert work.joinpath("billing.md").exists()  # files are never touched


def test_legacy_index_is_migrated(home, notes, capsys):
    from secondbrain.store import Store

    home.mkdir(parents=True)
    legacy = Store(home / "brain.db")
    legacy.add_root(notes)
    legacy.close()
    main(["status"])
    out = capsys.readouterr()
    assert "'default' collection" in out.err
    assert str(notes) in out.out
    assert not (home / "brain.db").exists()


def test_cli_reports_unreachable_ollama(monkeypatch, tmp_path, notes):
    monkeypatch.setenv("SB_OLLAMA_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("SB_HOME", str(tmp_path / "x"))
    with pytest.raises(SystemExit, match="ollama serve"):
        main(["add", str(notes)])


def _call(server, coro_fn):
    from mcp.client import Client

    async def run():
        async with Client(server) as client:
            return await coro_fn(client)

    return asyncio.run(run())


def _text(result):
    return "\n".join(c.text for c in result.content)


def test_mcp_all_collections(home, two_folders):
    from secondbrain.mcp_server import build_server

    work, personal = two_folders
    main(["create", "work", "-d", "Client projects"])
    main(["-c", "work", "add", str(work)])
    main(["-c", "personal", "add", str(personal)])
    server = build_server(Settings.from_env(), None, FakeEmbedder())

    async def scenario(client):
        names = {t.name for t in (await client.list_tools()).tools}
        assert names == {"list_collections", "search_notes", "read_note"}
        listing = _text(await client.call_tool("list_collections", {}))
        assert "Client projects" in listing and "personal" in listing
        # Two collections: the model must say which one.
        missing = await client.call_tool("search_notes", {"query": "billing"})
        assert missing.is_error and "Pass `collection`" in _text(missing)
        found = _text(await client.call_tool("search_notes", {"query": "billing", "collection": "work"}))
        assert "billing.md" in found and "garden.md" not in found
        # A file from another collection can't be read through this one.
        cross = await client.call_tool("read_note", {"path": str(personal / "garden.md"), "collection": "work"})
        assert cross.is_error
        own = await client.call_tool("read_note", {"path": str(personal / "garden.md"), "collection": "personal"})
        assert "tomatoes" in _text(own)

    _call(server, scenario)


def test_mcp_pinned_to_one_collection(home, two_folders, notes):
    from secondbrain.mcp_server import build_server

    work, personal = two_folders
    main(["-c", "work", "add", str(work)])
    main(["-c", "personal", "add", str(personal), str(notes)])
    server = build_server(Settings.from_env(), "personal", FakeEmbedder())

    async def scenario(client):
        listing = await client.call_tool("list_collections", {})
        assert [json.loads(c.text)["name"] for c in listing.content] == ["personal"]
        found = _text(await client.call_tool("search_notes", {"query": "tomatoes"}))
        assert "garden.md" in found
        other = await client.call_tool("search_notes", {"query": "billing", "collection": "work"})
        assert other.is_error
        pdf = _text(await client.call_tool("read_note", {"path": str(notes / "manual.pdf")}))
        assert "[p. 2]" in pdf
        denied = await client.call_tool("read_note", {"path": "/etc/passwd"})
        assert denied.is_error

    _call(server, scenario)
