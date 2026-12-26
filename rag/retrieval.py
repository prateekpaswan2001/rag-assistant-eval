"""Hybrid retrieval: BM25 plus local TF-IDF vectors, then reranking.

Honest scope note: the vector side is a deterministic TF-IDF vector built
locally with the standard library. It is a real sparse vector model, but it
is NOT a neural semantic embedding model. It will not match synonyms that
share no words. The EmbeddingModel interface below is the plug point where
a real embedding model, for example sentence-transformers, can replace the
TF-IDF vectors without changing retrieval, answering or evaluation code.
No paid API key is needed for anything in this repo.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Protocol

from .corpus import Chunk

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "why", "how",
    "when", "where", "which", "who", "does", "do", "did", "can", "could",
    "should", "would", "in", "on", "of", "to", "for", "and", "or", "with",
    "without", "from", "into", "by", "at", "as", "it", "its", "this",
    "that", "be", "been", "being", "you", "your", "we", "our", "they",
    "them", "then", "than", "so", "if", "but", "not", "no", "yes",
    "explain", "describe", "tell", "me", "about", "give", "list",
}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9+#.-]*", text.lower())
    cleaned = []
    for token in tokens:
        token = token.strip(".-")
        if token and token not in STOPWORDS:
            cleaned.append(token)
    return cleaned


class EmbeddingModel(Protocol):
    """Plug point for a real embedding model.

    Implement embed(texts) returning one float vector per text, then pass
    the model to HybridIndex. The rest of the system does not change.
    """

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class TfidfVectorizer:
    """Deterministic local sparse vectors. Free, offline, reproducible."""

    def __init__(self) -> None:
        self.idf: dict[str, float] = {}
        self.vocab: list[str] = []
        self.index_of: dict[str, int] = {}

    def fit(self, texts: list[str]) -> None:
        doc_freq: Counter = Counter()
        for text in texts:
            for token in set(tokenize(text)):
                doc_freq[token] += 1
        n = max(len(texts), 1)
        self.vocab = sorted(doc_freq)
        self.index_of = {token: i for i, token in enumerate(self.vocab)}
        self.idf = {
            token: math.log(1.0 + (n - df + 0.5) / (df + 0.5)) + 1.0
            for token, df in doc_freq.items()
        }

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            counts = Counter(tokenize(text))
            vec = [0.0] * len(self.vocab)
            for token, count in counts.items():
                pos = self.index_of.get(token)
                if pos is not None:
                    vec[pos] = (1.0 + math.log(count)) * self.idf[token]
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class ScoredChunk:
    chunk: Chunk
    bm25: float
    vector: float
    hybrid: float
    rerank: float
    coverage: float


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedding_model=None) -> None:
        self.chunks = chunks
        self.chunk_tokens = [tokenize(c.title + " " + c.section + " " + c.text) for c in chunks]
        self.doc_lengths = [len(t) for t in self.chunk_tokens]
        self.avg_len = sum(self.doc_lengths) / max(len(self.doc_lengths), 1)
        self.term_freqs = [Counter(t) for t in self.chunk_tokens]
        doc_freq: Counter = Counter()
        for tokens in self.chunk_tokens:
            for token in set(tokens):
                doc_freq[token] += 1
        n = max(len(chunks), 1)
        self.bm25_idf = {
            token: math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for token, df in doc_freq.items()
        }
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, tokens in enumerate(self.chunk_tokens):
            for token in set(tokens):
                self.postings[token].append(i)

        texts = [c.title + " " + c.section + " " + c.text for c in chunks]
        if embedding_model is None:
            vectorizer = TfidfVectorizer()
            vectorizer.fit(texts)
            self.embedding_model = vectorizer
        else:
            self.embedding_model = embedding_model
        self.vectors = self.embedding_model.embed(texts)

    def _bm25_scores(self, query_tokens: list[str]) -> dict[int, float]:
        k1, b = 1.5, 0.75
        scores: dict[int, float] = defaultdict(float)
        for token in query_tokens:
            idf = self.bm25_idf.get(token)
            if idf is None:
                continue
            for i in self.postings.get(token, []):
                tf = self.term_freqs[i][token]
                denom = tf + k1 * (1.0 - b + b * self.doc_lengths[i] / self.avg_len)
                scores[i] += idf * (tf * (k1 + 1.0)) / denom
        return scores

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid_rerank",
    ) -> list[ScoredChunk]:
        """Modes: bm25, hybrid, hybrid_rerank. Used for ablation study."""
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        bm25 = self._bm25_scores(query_tokens)
        query_vec = self.embedding_model.embed([query])[0]
        vector_scores = {i: cosine(query_vec, vec) for i, vec in enumerate(self.vectors)}

        candidate_ids = set(bm25) | {i for i, s in vector_scores.items() if s > 0.02}
        if mode == "bm25":
            ranked = sorted(candidate_ids, key=lambda i: bm25.get(i, 0.0), reverse=True)
            hybrid = {i: bm25.get(i, 0.0) for i in ranked}
        else:
            # Reciprocal rank fusion: combines two rankings without needing
            # score scales to match. RRF score = sum of 1 / (60 + rank).
            bm25_rank = {
                i: r for r, i in enumerate(
                    sorted(candidate_ids, key=lambda i: bm25.get(i, 0.0), reverse=True)
                )
            }
            vec_rank = {
                i: r for r, i in enumerate(
                    sorted(candidate_ids, key=lambda i: vector_scores.get(i, 0.0), reverse=True)
                )
            }
            hybrid = {
                i: 1.0 / (60 + bm25_rank[i]) + 1.0 / (60 + vec_rank[i])
                for i in candidate_ids
            }
            ranked = sorted(candidate_ids, key=lambda i: hybrid[i], reverse=True)

        results: list[ScoredChunk] = []
        query_set = set(query_tokens)
        for i in ranked[: max(top_k * 4, top_k)]:
            chunk = self.chunks[i]
            chunk_set = set(self.chunk_tokens[i])
            coverage = len(query_set & chunk_set) / max(len(query_set), 1)
            rerank = hybrid[i]
            if mode == "hybrid_rerank":
                rerank = self._rerank_score(query, query_set, chunk, hybrid[i], coverage)
            results.append(
                ScoredChunk(
                    chunk=chunk,
                    bm25=round(bm25.get(i, 0.0), 4),
                    vector=round(vector_scores.get(i, 0.0), 4),
                    hybrid=round(hybrid[i], 6),
                    rerank=round(rerank, 6),
                    coverage=round(coverage, 4),
                )
            )
        if mode == "hybrid_rerank":
            results.sort(key=lambda r: r.rerank, reverse=True)
        return results[:top_k]

    def _rerank_score(self, query, query_set, chunk, hybrid, coverage) -> float:
        """Simple cross feature reranker over the top candidates.

        Features: hybrid rank score, query term coverage, title match,
        section match, exact phrase match, and a small length penalty so
        very long chunks do not win only by containing more words. This is
        a documented heuristic reranker, not a trained cross encoder.
        """
        title_tokens = set(tokenize(chunk.title))
        section_tokens = set(tokenize(chunk.section))
        title_match = len(query_set & title_tokens) / max(len(query_set), 1)
        section_match = len(query_set & section_tokens) / max(len(query_set), 1)
        phrase = 1.0 if query.lower().strip("?") in (chunk.title + " " + chunk.text).lower() else 0.0
        length_penalty = min(len(chunk.text) / 2000.0, 0.2)
        return (
            hybrid * 10.0
            + coverage * 0.45
            + title_match * 0.25
            + section_match * 0.15
            + phrase * 0.10
            - length_penalty * 0.05
        )
