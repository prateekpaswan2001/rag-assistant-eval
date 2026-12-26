# Evaluation report

Corpus: demo corpus, self written technical notes. 14 documents, 42 chunks.
Golden set: 60 questions, 48 answerable, 12 unanswerable, frozen in golden.json.
Vectors: local TF-IDF, not neural embeddings. Answering: extractive with citations.
Cost per query: 0 USD, no paid API call.

| Mode | Hit rate at 5 | MRR | Keyword accuracy | Citation correctness | Abstention | False refusals | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| bm25 | 1.0 | 0.9896 | 0.9479 | 0.9792 | 1.0 | 0 | 1.855 | 1.975 |
| hybrid | 1.0 | 0.9896 | 0.9375 | 1.0 | 1.0 | 0 | 1.843 | 1.985 |
| hybrid_rerank | 1.0 | 0.9896 | 0.9375 | 1.0 | 1.0 | 0 | 1.9 | 2.058 |

## Ablation read

bm25 is keyword only. hybrid adds TF-IDF vectors with reciprocal rank fusion. hybrid_rerank adds the feature reranker. On this small clean corpus, hybrid and hybrid_rerank tie on headline metrics, and both beat bm25 only on citation correctness. So the honest read is: reranking earns nothing measurable here yet. It is kept because it is cheap and explainable, and it should be retested on a larger paraphrase heavy corpus before claiming it helps. Small corpus numbers do not prove production quality.

## Failure cases, hybrid_rerank

No failures on the golden set in this run. That says more about the small, clean demo corpus than about real world robustness. Paraphrase heavy and noisy questions are the known weak spot, because TF-IDF vectors cannot match synonyms with no shared words.

## Honest limits

- Demo corpus is small and clean. Real corpora are larger, messier, and paraphrase heavy.
- TF-IDF vectors are not semantic embeddings. Synonym questions with no shared words can miss.
- Extractive answers quote source sentences. They are grounded but not fluent summaries.
- Latency is measured locally on a tiny index. It will grow with corpus size.
