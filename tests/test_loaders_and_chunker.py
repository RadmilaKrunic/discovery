import pytest

from secondbrain.chunker import chunk_blocks
from secondbrain.loaders import Block, LoaderError, load
from tests.conftest import make_pdf


def test_markdown_strips_front_matter(notes):
    (block,) = load(notes / "garden.md")
    assert "tags:" not in block.text
    assert block.text.startswith("# Garden")


def test_docx_headings_become_markdown(notes):
    (block,) = load(notes / "projects" / "plan.docx")
    assert block.text.startswith("# Quarterly plan")
    assert "billing dashboard" in block.text


def test_html_drops_scripts_and_keeps_structure(notes):
    (block,) = load(notes / "projects" / "recipe.html")
    assert "var x" not in block.text
    assert "# Pancakes" in block.text
    assert "Rest the batter" in block.text


def test_pdf_pages_have_locators(notes):
    blocks = load(notes / "manual.pdf")
    assert [b.locator for b in blocks] == ["p. 1", "p. 2"]
    assert "descaling" in blocks[0].text


def test_pdf_without_text_is_flagged_for_ocr(tmp_path):
    path = tmp_path / "scan.pdf"
    make_pdf(path, [""])
    with pytest.raises(LoaderError, match="OCR"):
        load(path)


def test_chunker_tracks_heading_path():
    text = "# Garden\n\nIntro.\n\n## Tomatoes\n\nPlant after frost.\n\n## Roses\n\nPrune in Feb."
    chunks = chunk_blocks([Block(text)])
    assert [c.heading for c in chunks] == ["Garden", "Garden > Tomatoes", "Garden > Roses"]
    assert chunks[1].text == "Plant after frost."


def test_chunker_respects_size_and_overlaps():
    paragraphs = [f"Paragraph {i} " + "word " * 40 for i in range(30)]
    chunks = chunk_blocks([Block("\n\n".join(paragraphs))], max_chars=1000, overlap_chars=300)
    assert len(chunks) > 3
    assert all(len(c.text) <= 1000 for c in chunks)
    # The last paragraph of one chunk opens the next one.
    first_last = chunks[0].text.split("\n\n")[-1]
    assert chunks[1].text.startswith(first_last)


def test_chunker_splits_huge_paragraph():
    giant = "This is a sentence. " * 500
    chunks = chunk_blocks([Block(giant)], max_chars=800, overlap_chars=0)
    assert all(len(c.text) <= 800 for c in chunks)
    assert sum(len(c.text) for c in chunks) >= len(giant.strip()) - len(chunks)
