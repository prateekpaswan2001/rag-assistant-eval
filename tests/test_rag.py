"""Tests. Runnable with pytest or python3 -m unittest discover -s tests."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.corpus import all_chunks, load_corpus  # noqa: E402
from rag.retrieval import HybridIndex, TfidfVectorizer, tokenize  # noqa: E402
from rag.service import RagService  # noqa: E402


class TestCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents = load_corpus(ROOT / "data" / "corpus")
        cls.chunks = all_chunks(cls.documents)

    def test_at_least_12_documents(self):
        self.assertGreaterEqual(len(self.documents), 12)

    def test_chunks_have_metadata(self):
        for chunk in self.chunks:
            self.assertTrue(chunk.doc_id)
            self.assertTrue(chunk.chunk_id)
            self.assertTrue(chunk.title)
            self.assertTrue(chunk.section)
            self.assertIn("demo corpus", chunk.metadata["source"])

    def test_chunk_ids_unique_per_document(self):
        seen = set()
        for chunk in self.chunks:
            key = (chunk.doc_id, chunk.chunk_id)
            self.assertNotIn(key, seen)
            seen.add(key)


class TestRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = RagService()

    def test_tokenize_removes_stopwords(self):
        self.assertEqual(tokenize("What is the token bucket?"), ["token", "bucket"])

    def test_tfidf_vectors_are_normalised(self):
        vec = TfidfVectorizer()
        vec.fit(["redis lua atomic script", "token bucket refill"])
        vectors = vec.embed(["redis script"])
        norm = sum(v * v for v in vectors[0]) ** 0.5
        self.assertAlmostEqual(norm, 1.0, places=5)

    def test_bm25_finds_exact_term_document(self):
        results = self.service.index.search("EVALSHA NOSCRIPT digest", mode="bm25")
        self.assertEqual(results[0].chunk.doc_id, "redis-lua")

    def test_hybrid_finds_expected_document(self):
        results = self.service.index.search("reciprocal rank fusion ranked lists", mode="hybrid")
        self.assertEqual(results[0].chunk.doc_id, "hybrid-search")

    def test_rerank_returns_top_k(self):
        results = self.service.index.search("chunk overlap boundary", top_k=3, mode="hybrid_rerank")
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].chunk.doc_id, "chunking")

    def test_empty_query_returns_nothing(self):
        self.assertEqual(self.service.index.search("what is the"), [])


class TestAnswering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = RagService()

    def test_answer_has_citations(self):
        result = self.service.ask("How does a token bucket refill tokens?")
        self.assertFalse(result["refused"])
        self.assertTrue(result["citations"])
        self.assertIn("[token-bucket:", result["answer"])

    def test_unanswerable_question_is_refused(self):
        result = self.service.ask("Who won the cricket world cup final last year?")
        self.assertTrue(result["refused"])
        self.assertEqual(result["citations"], [])

    def test_cost_is_zero_and_latency_reported(self):
        result = self.service.ask("What is BM25 length normalisation?")
        self.assertEqual(result["cost_usd"], 0.0)
        self.assertGreaterEqual(result["latency_ms"], 0.0)

    def test_health_reports_counts(self):
        health = self.service.health()
        self.assertEqual(health["status"], "ok")
        self.assertGreaterEqual(health["documents"], 12)
        self.assertGreater(health["chunks"], health["documents"])


class TestGoldenSet(unittest.TestCase):
    def test_golden_set_shape(self):
        golden = json.loads((ROOT / "eval" / "golden.json").read_text(encoding="utf-8"))
        questions = golden["questions"]
        self.assertEqual(len(questions), 60)
        self.assertEqual(sum(1 for q in questions if q["answerable"]), 48)
        self.assertEqual(sum(1 for q in questions if not q["answerable"]), 12)
        for item in questions:
            if item["answerable"]:
                self.assertTrue(item["expected_doc"])
                self.assertTrue(item["answer_keywords"])

    def test_index_builds_from_chunks(self):
        documents = load_corpus(ROOT / "data" / "corpus")
        index = HybridIndex(all_chunks(documents))
        self.assertEqual(len(index.vectors), len(index.chunks))


if __name__ == "__main__":
    unittest.main()
