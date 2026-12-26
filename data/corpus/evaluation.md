# Evaluating a RAG System

## Golden set

A golden set is a fixed list of questions with expected documents, expected answer keywords, and unanswerable questions mixed in. The golden set must stay frozen while tuning, or improvements cannot be compared. Fifty to two hundred questions is a practical size for a small system.

## Retrieval metrics

Hit rate at k measures how often the expected document appears in the top k results. Mean reciprocal rank rewards putting the expected document near the top, not just inside the list. Both metrics should be reported, because hit rate alone hides ranking quality.

## Ablation studies

An ablation study removes one component at a time and measures the change, for example hybrid search versus BM25 only. Ablations prove each component earns its complexity. Without ablation, a team cannot tell whether reranking helps or only adds latency.
