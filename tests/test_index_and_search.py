import os

import pytest

from secondbrain.answer import answer, build_messages
from secondbrain.indexer import index_roots
from secondbrain.mcp_server import _resolve_inside_roots  # noqa: F401
from secondbrain.search import hybrid_search
from secondbrain.store import EmbeddingMismatch


def _index(store, embedder, root):
    store.add_root(root)
    return index_roots(store, embedder, chunk_chars=3000, overlap_chars=400)


def test_indexes_all_supported_types(store, embedder, notes):
    stats = _index(store, embedder, notes)
    assert stats.added == 4 and not stats.failed
    paths = {os.path.basename(p) for p in store.file_paths_under(notes)}
    assert paths == {"garden.md", "plan.docx", "recipe.html", "manual.pdf"}


def test_reindex_skips_unchanged_and_picks_up_edits(store, embedder, notes):
    _index(store, embedder, notes)
    calls = embedder.document_calls

    stats = index_roots(store, embedder)
    assert stats.unchanged == 4 and embedder.document_calls == calls

    garden = notes / "garden.md"
    garden.write_text(garden.read_text() + "\n## Basil\n\nPinch basil flowers off.\n")
    stats = index_roots(store, embedder)
    assert stats.updated == 1 and stats.unchanged == 3
    assert embedder.document_calls == calls + 1

    # Touching a file without changing it must not re-embed.
    os.utime(garden, None)
    stats = index_roots(store, embedder)
    assert stats.unchanged == 4 and embedder.document_calls == calls + 1


def test_deleted_files_leave_the_index(store, embedder, notes):
    _index(store, embedder, notes)
    (notes / "manual.pdf").unlink()
    stats = index_roots(store, embedder)
    assert stats.removed == 1
    hits = hybrid_search(store, embedder, "espresso descaling", k=5)
    assert all("manual.pdf" not in h.path for h in hits)


@pytest.mark.parametrize(
    "query, expected_file, locator",
    [
        ("when should I plant tomatoes", "garden.md", None),
        ("billing dashboard launch", "plan.docx", None),
        ("pancake batter", "recipe.html", None),
        ("warranty receipt", "manual.pdf", "p. 2"),
    ],
)
def test_hybrid_search_finds_the_right_source(store, embedder, notes, query, expected_file, locator):
    _index(store, embedder, notes)
    top = hybrid_search(store, embedder, query, k=3)[0]
    assert top.path.endswith(expected_file)
    if locator:
        assert top.locator == locator


def test_answer_numbers_sources_for_citation(store, embedder, notes):
    _index(store, embedder, notes)
    hits = hybrid_search(store, embedder, "tomatoes", k=2)
    messages = build_messages("When do I plant tomatoes?", hits)
    assert "[1] " in messages[1]["content"] and "garden.md" in messages[1]["content"]
    result = answer("When do I plant tomatoes?", hits, lambda m: "After the last frost in May [1].")
    assert result.sources[0].path.endswith("garden.md")


def test_answer_without_hits_does_not_call_model():
    result = answer("anything", [], lambda m: pytest.fail("model should not be called"))
    assert result.sources == []


def test_changing_embedding_model_requires_rebuild(store, embedder, notes):
    _index(store, embedder, notes)
    with pytest.raises(EmbeddingMismatch):
        store.ensure_vectors("ollama:other-model", 768)
    store.reset()
    store.ensure_vectors("ollama:other-model", 768)  # fine after a rebuild


def test_remove_root_drops_its_files(store, embedder, notes):
    _index(store, embedder, notes)
    assert store.remove_root(notes) == 4
    assert store.stats()["files"] == 0


def test_mcp_read_is_limited_to_indexed_folders(store, notes, tmp_path):
    store.add_root(notes)
    assert _resolve_inside_roots(store, str(notes / "garden.md")).name == "garden.md"
    for outside in (tmp_path / "secret.md", notes / ".." / "secret.md"):
        with pytest.raises(ValueError):
            _resolve_inside_roots(store, str(outside))
