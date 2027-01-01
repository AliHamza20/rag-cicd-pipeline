from __future__ import annotations

import pytest

from rag import Answer, Hit, answer, build_prompt, chunk_text, cosine, retrieve


def test_chunk_text_empty_and_validation() -> None:
    assert chunk_text("", 10, 2) == []
    with pytest.raises(ValueError):
        chunk_text("hello", 0, 0)
    with pytest.raises(ValueError):
        chunk_text("hello", 5, -1)
    with pytest.raises(ValueError):
        chunk_text("hello", 5, 5)
    with pytest.raises(ValueError):
        chunk_text("hello", 5, 6)


def test_chunk_text_overlap_and_exact_boundary() -> None:
    assert chunk_text("abcdefghij", 4, 1) == ["abcd", "defg", "ghij"]
    assert chunk_text("abcdef", 6, 2) == ["abcdef"]


def test_cosine_basic_and_zero_vectors() -> None:
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert cosine([1.0, 2.0], [0.0, 0.0]) == 0.0
    assert cosine([], [1.0]) == 0.0
    assert cosine([1.0, 2.0], [1.0]) == 0.0


def test_retrieve_ranking_threshold_and_tie_order() -> None:
    index = [
        ("a.md", "chunk a", [1.0, 0.0], 0),
        ("b.md", "chunk b", [1.0, 0.0], 1),
        ("c.md", "chunk c", [0.2, 0.8], 2),
        ("d.md", "chunk d", [0.9, 0.1], 3),
    ]
    fake_embed = lambda _q: [1.0, 0.0]

    hits = retrieve("q", index, fake_embed, k=3, min_score=0.3)
    assert [h.source for h in hits] == ["a.md", "b.md", "d.md"]
    assert retrieve("q", index, fake_embed, k=0, min_score=0.3) == []


def test_build_prompt_contains_question_and_sources() -> None:
    hits = [
        Hit(source="doc1.md", text="Raft uses quorums.", score=0.9, order=0),
        Hit(source="doc2.md", text="CI runs tests.", score=0.7, order=1),
    ]
    prompt = build_prompt("How does Raft work?", hits)
    assert "How does Raft work?" in prompt
    assert "doc1.md" in prompt
    assert "doc2.md" in prompt
    assert "ONLY" in prompt


def test_answer_abstains_without_calling_llm() -> None:
    def fail_llm(_prompt: str) -> str:
        raise AssertionError("LLM must not be called when no hits pass threshold")

    index = [("doc1.md", "unrelated", [0.0, 1.0], 0)]
    res = answer("q", index, lambda _q: [1.0, 0.0], fail_llm, k=3, min_score=0.5)
    assert res == Answer(text="I don't know", sources=[])


def test_answer_returns_grounded_reply_and_deduped_sources() -> None:
    index = [
        ("doc1.md", "chunk 1", [1.0, 0.0], 0),
        ("doc1.md", "chunk 2", [0.95, 0.05], 1),
        ("doc2.md", "chunk 3", [0.8, 0.2], 2),
    ]
    seen_prompts: list[str] = []

    def fake_llm(prompt: str) -> str:
        seen_prompts.append(prompt)
        return "Grounded answer"

    res = answer("q", index, lambda _q: [1.0, 0.0], fake_llm, k=3, min_score=0.3)
    assert res.text == "Grounded answer"
    assert res.sources == ["doc1.md", "doc2.md"]
    assert len(seen_prompts) == 1
def test_chunk_text_no_overlap_and_tail_boundary() -> None:
    assert chunk_text("abcdef", 3, 0) == ["abc", "def"]
    assert chunk_text("abcde", 4, 2) == ["abcd", "cde"]


def test_retrieve_exact_min_score_and_defaults() -> None:
    index = [
        ("exact.md", "exact match", [0.5, 0.8660254037844386], 0),
        ("below.md", "just below", [0.49, 0.8717797887081346], 1),
        ("top1.md", "best 1", [1.0, 0.0], 2),
        ("top2.md", "best 2", [0.9, 0.4358898943540673], 3),
    ]
    fake_embed = lambda _q: [1.0, 0.0]

    hits = retrieve("q", index, fake_embed, k=3, min_score=0.5)
    assert [h.source for h in hits] == ["top1.md", "top2.md", "exact.md"]

    default_hits = retrieve("q", index, fake_embed)
    assert len(default_hits) == 3
    assert [h.source for h in default_hits] == ["top1.md", "top2.md", "exact.md"]


def test_build_prompt_empty_hits_and_exact_format() -> None:
    empty_prompt = build_prompt("Any question?", [])
    assert "(no chunks)" in empty_prompt
    assert "Any question?" in empty_prompt
    assert "I don't know" in empty_prompt

    hits = [Hit(source="a.md", text="Hello world", score=1.0, order=0)]
    prompt = build_prompt("Say hi", hits)
    assert "[1] source=a.md\nHello world" in prompt
    assert "Question: Say hi" in prompt
    assert prompt.endswith("Answer:")


def test_answer_uses_default_k_and_min_score() -> None:
    index = [
        ("a.md", "one", [1.0, 0.0], 0),
        ("b.md", "two", [0.9, 0.4358898943540673], 1),
        ("c.md", "three", [0.8, 0.6], 2),
        ("d.md", "four", [0.7, 0.714142842854285], 3),
    ]
    res = answer("q", index, lambda _q: [1.0, 0.0], lambda _p: "ok")
    assert res.text == "ok"
    assert res.sources == ["a.md", "b.md", "c.md"]
