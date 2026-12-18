import hashlib
import math
import re
from pathlib import Path

import pytest

from secondbrain.store import Store


class FakeEmbedder:
    """Deterministic bag-of-words embedder so tests run without Ollama."""

    name = "fake:bow"
    dim = 64

    def __init__(self):
        self.document_calls = 0
        self.documents_embedded = 0

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        self.document_calls += 1
        self.documents_embedded += len(texts)
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def make_pdf(path: Path, pages: list[str]) -> None:
    """Write a minimal valid PDF with one line of text per page."""
    objects = []
    n_pages = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n_pages))
    objects.append("<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>")
    font_id = 3 + 2 * n_pages
    for i, text in enumerate(pages):
        content_id = 4 + 2 * i
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>"
        )
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(out)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "brain.db")
    yield s
    s.close()


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def notes(tmp_path):
    import docx

    root = tmp_path / "notes"
    (root / "projects").mkdir(parents=True)
    (root / ".obsidian").mkdir()
    (root / ".obsidian" / "config.md").write_text("should be ignored")
    (root / "garden.md").write_text(
        "---\ntags: [home]\n---\n# Garden\n\n## Tomatoes\n\nPlant tomatoes after the last frost in May.\n\n"
        "## Roses\n\nPrune roses in late February.\n"
    )
    document = docx.Document()
    document.add_heading("Quarterly plan", level=1)
    document.add_paragraph("The Q3 goal is to launch the billing dashboard by September.")
    document.save(root / "projects" / "plan.docx")
    (root / "projects" / "recipe.html").write_text(
        "<html><head><title>Pancakes</title><script>var x=1;</script></head><body>"
        "<h1>Pancakes</h1><p>Whisk flour, eggs and buttermilk.</p><ul><li>Rest the batter 10 minutes</li></ul>"
        "</body></html>"
    )
    make_pdf(root / "manual.pdf", [
        "The espresso machine needs descaling every three months.",
        "Warranty claims require the original receipt and serial number.",
    ])
    (root / "ignored.xyz").write_text("not a supported file")
    return root
