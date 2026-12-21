"""Answer a question from retrieved chunks, with numbered citations."""

from __future__ import annotations

from dataclasses import dataclass

from .store import Hit

SYSTEM_PROMPT = """You are a personal knowledge assistant. Answer the user's question using ONLY the numbered sources provided.
Rules:
- Cite every claim with the source number in square brackets, like [1] or [2][3].
- If the sources do not contain the answer, say so plainly. Do not guess or use outside knowledge.
- Be concise. Prefer bullet points for lists of facts."""


@dataclass
class Answer:
    text: str
    sources: list[Hit]


def build_messages(question: str, hits: list[Hit], purpose: str = "") -> list[dict]:
    blocks = [f"[{i}] {hit.citation()}\n{hit.text}" for i, hit in enumerate(hits, start=1)]
    context = "\n\n---\n\n".join(blocks) if blocks else "(no sources found)"
    return [
        {"role": "system", "content": SYSTEM_PROMPT + (f"\nThis knowledge base is for: {purpose}" if purpose else "")},
        {"role": "user", "content": f"Sources:\n\n{context}\n\nQuestion: {question}"},
    ]


def answer(question: str, hits: list[Hit], chat_fn, purpose: str = "") -> Answer:
    """chat_fn takes a list of chat messages and returns the model's reply text."""
    if not hits:
        return Answer("I couldn't find anything about that in your indexed folders.", [])
    return Answer(chat_fn(build_messages(question, hits, purpose)), hits)
