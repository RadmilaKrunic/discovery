"""Minimal Ollama client (stdlib only) for embeddings and chat."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Protocol


class OllamaError(RuntimeError):
    pass


def _post(url: str, payload: dict, timeout: float = 300) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        hint = ""
        if exc.code == 404 and "model" in payload:
            hint = f" Run: ollama pull {payload['model']}"
        raise OllamaError(f"Ollama returned {exc.code}: {body}.{hint}") from exc
    except urllib.error.URLError as exc:
        raise OllamaError(
            f"Can't reach Ollama at {url} ({exc.reason}). Is it running? Start it with: ollama serve"
        ) from exc


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


# Some embedding models are trained with task prefixes and work noticeably
# better when you use them.
_PREFIXES = {
    "nomic-embed-text": ("search_document: ", "search_query: "),
    "mxbai-embed-large": ("", "Represent this sentence for searching relevant passages: "),
}


class OllamaEmbedder:
    def __init__(self, base_url: str, model: str, batch_size: int = 32):
        self.base_url = base_url
        self.model = model
        self.name = f"ollama:{model}"
        self.batch_size = batch_size
        self._doc_prefix, self._query_prefix = _PREFIXES.get(model.split(":")[0], ("", ""))

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            data = _post(f"{self.base_url}/api/embed", {"model": self.model, "input": batch})
            vectors.extend(data["embeddings"])
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self._doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self._query_prefix + text])[0]


def chat(base_url: str, model: str, messages: list[dict], temperature: float = 0.1) -> str:
    data = _post(
        f"{base_url}/api/chat",
        {"model": model, "messages": messages, "stream": False, "options": {"temperature": temperature}},
    )
    return data["message"]["content"]
