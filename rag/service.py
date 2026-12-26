"""Service layer shared by the HTTP app, tests and evaluation harness."""

from __future__ import annotations

import time
from pathlib import Path

from .answering import compose_answer
from .corpus import all_chunks, load_corpus
from .retrieval import HybridIndex

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = ROOT / "data" / "corpus"


class RagService:
    def __init__(self, corpus_dir: str | Path = DEFAULT_CORPUS) -> None:
        self.documents = load_corpus(corpus_dir)
        self.chunks = all_chunks(self.documents)
        self.index = HybridIndex(self.chunks)

    def health(self) -> dict:
        return {
            "status": "ok",
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "corpus": "demo corpus, self written technical notes",
            "embedding": "local TF-IDF vectors, no paid API key",
        }

    def list_documents(self) -> list[dict]:
        return [
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "chunks": [c.chunk_id for c in doc.chunks],
            }
            for doc in self.documents
        ]

    def ask(self, question: str, top_k: int = 5, mode: str = "hybrid_rerank") -> dict:
        start = time.perf_counter()
        results = self.index.search(question, top_k=top_k, mode=mode)
        composed = compose_answer(question, results)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return {
            "question": question,
            "answer": composed["answer"],
            "refused": composed["refused"],
            "citations": composed["citations"],
            "evidence": composed["evidence"],
            "gate": composed.get("gate", {}),
            "latency_ms": round(latency_ms, 3),
            "cost_usd": 0.0,
            "cost_note": "local extractive answering, no paid API call",
        }
