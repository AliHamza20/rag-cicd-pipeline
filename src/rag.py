from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable


@dataclass(frozen=True)
class Hit:
    source: str
    text: str
    score: float
    order: int


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[str]


EmbedFn = Callable[[str], list[float]]
LlmFn = Callable[[str], str]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Invalid chunk size or overlap")
    if text == "":
        return []

    step = size - overlap
    chunks: list[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start += step

    return chunks


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0

    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def retrieve(
    query: str,
    index: list[tuple[str, str, list[float], int]],
    embed: EmbedFn,
    k: int = 3,
    min_score: float = 0.3,
) -> list[Hit]:
    if k <= 0:
        return []

    q_vec = embed(query)
    hits: list[Hit] = []
    for source, text, vec, order in index:
        score = cosine(q_vec, vec)
        if score >= min_score:
            hits.append(Hit(source=source, text=text, score=score, order=order))

    hits.sort(key=lambda h: (-h.score, h.order))
    return hits[:k]


def build_prompt(question: str, hits: list[Hit]) -> str:
    context_parts = [
        f"[{i}] source={hit.source}\n{hit.text}"
        for i, hit in enumerate(hits, start=1)
    ]
    context_block = "\n\n".join(context_parts) if context_parts else "(no chunks)"
    return (
        "Answer the question ONLY using the provided context chunks. "
        "If the answer is not in the chunks, reply \"I don't know\".\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def answer(
    question: str,
    index: list[tuple[str, str, list[float], int]],
    embed: EmbedFn,
    llm: LlmFn,
    k: int = 3,
    min_score: float = 0.3,
) -> Answer:
    hits = retrieve(query=question, index=index, embed=embed, k=k, min_score=min_score)
    if not hits:
        return Answer(text="I don't know", sources=[])

    prompt = build_prompt(question, hits)
    reply = llm(prompt)

    seen: set[str] = set()
    sources: list[str] = []
    for hit in hits:
        if hit.source not in seen:
            seen.add(hit.source)
            sources.append(hit.source)

    return Answer(text=reply, sources=sources)
