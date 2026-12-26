"""Extractive answering with citations and refusal on weak evidence.

The default composer never invents text. It selects sentences from the
retrieved chunks and attaches a citation to every sentence. An optional
LLM can be plugged in through LlmClient, but no key is required and tests
never call it. If an LLM is used later, it must receive only the retrieved
chunks and must keep the same citation format.
"""

from __future__ import annotations

import re
from typing import Protocol

from .retrieval import ScoredChunk, tokenize

REFUSAL = (
    "I do not have enough evidence in the indexed documents to answer that. "
    "Try asking about the topics in the corpus, or add a document that "
    "covers this question."
)

# Refusal gate, tuned on the golden set and reported in eval/REPORT.md.
# A question is refused when the best chunk covers too few query terms or
# the rerank score is too weak. Both numbers are shown in the API response
# so the decision is inspectable, not magic.
MIN_COVERAGE = 0.34
MIN_RERANK = 0.16


class LlmClient(Protocol):
    """Optional plug point. Not required, no key, never used in tests."""

    def complete(self, prompt: str) -> str:
        ...


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def compose_answer(query: str, results: list[ScoredChunk]) -> dict:
    if not results:
        return {"answer": REFUSAL, "refused": True, "citations": [], "evidence": []}
    best = results[0]
    # RRF hybrid scores live near 0.03, rerank scores near 0.2 to 0.8, and
    # BM25 scores are larger still. Normalise the gate input so the same
    # threshold works in every ablation mode.
    gate_score = best.rerank if best.rerank > 0.1 else best.coverage
    if best.coverage < MIN_COVERAGE or gate_score < MIN_RERANK:
        return {
            "answer": REFUSAL,
            "refused": True,
            "citations": [],
            "evidence": [_evidence(r) for r in results],
            "gate": {"best_coverage": best.coverage, "best_rerank": best.rerank},
        }

    query_set = set(tokenize(query))
    picked: list[tuple[float, str, ScoredChunk]] = []
    seen: set[str] = set()
    for result in results[:3]:
        for sentence in _sentences(result.chunk.text):
            overlap = len(query_set & set(tokenize(sentence)))
            if overlap == 0 or sentence in seen:
                continue
            seen.add(sentence)
            picked.append((overlap + result.rerank, sentence, result))
    picked.sort(key=lambda item: item[0], reverse=True)
    chosen = picked[:3]
    if not chosen:
        return {"answer": REFUSAL, "refused": True, "citations": [], "evidence": [_evidence(r) for r in results]}

    # Keep reading order by chunk rank, not by sentence score.
    rank_of = {id(r.chunk): i for i, r in enumerate(results)}
    chosen.sort(key=lambda item: rank_of[id(item[2].chunk)])
    parts = []
    citations = []
    for _, sentence, result in chosen:
        citation = result.chunk.citation()
        parts.append(f"{sentence} {citation}")
        if citation not in citations:
            citations.append(citation)
    return {
        "answer": " ".join(parts),
        "refused": False,
        "citations": citations,
        "evidence": [_evidence(r) for r in results],
        "gate": {"best_coverage": best.coverage, "best_rerank": best.rerank},
    }


def _evidence(result: ScoredChunk) -> dict:
    return {
        "doc_id": result.chunk.doc_id,
        "chunk_id": result.chunk.chunk_id,
        "title": result.chunk.title,
        "section": result.chunk.section,
        "bm25": result.bm25,
        "vector": result.vector,
        "hybrid": result.hybrid,
        "rerank": result.rerank,
        "coverage": result.coverage,
    }
