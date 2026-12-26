# RAG Assistant with Evaluation Harness

A retrieval augmented generation assistant that answers only from retrieved
chunks, cites every claim, refuses when evidence is weak, and proves its
quality with a frozen 60 question evaluation harness. The differentiator is
not the chat. The differentiator is the measurement.

Corpus note: the bundled corpus is a demo corpus of self written technical
notes on rate limiting, Redis, search, RAG evaluation, FastAPI, Docker,
pgvector, and webhooks. It is labelled demo corpus in code, API responses,
and reports. It is not official documentation and it is not copied text.

## Architecture

```text
data/corpus/*.md          14 documents, 42 chunks, section level chunking
        |
rag/corpus.py             load, chunk, metadata for citations
        |
rag/retrieval.py          BM25 plus local TF-IDF vectors, reciprocal rank
                          fusion, feature reranker, embedding plug point
        |
rag/answering.py          extractive answer composer, citation per
                          sentence, refusal gate on weak evidence
        |
rag/service.py            shared service layer, latency and cost fields
        |
app.py                    FastAPI when installed, stdlib HTTP server
                          otherwise, same endpoints either way
        |
eval/run_eval.py          60 question golden set, metrics, ablations,
                          results.json and REPORT.md
```

## Honest design choices

- Vectors are local TF-IDF sparse vectors, built with the standard library.
  They are real vectors with cosine similarity, but they are NOT neural
  semantic embeddings. Synonyms with no shared words can miss. The
  `EmbeddingModel` interface in `rag/retrieval.py` is the plug point for a
  real embedding model later, with no other code change.
- Answering is extractive. Sentences come from retrieved chunks, each with
  a `[doc_id:chunk_id]` citation. An optional `LlmClient` interface exists,
  but no key is required and tests never call an LLM.
- The reranker is a documented feature reranker: hybrid score, term
  coverage, title match, section match, exact phrase, length penalty. It
  is not a trained cross encoder.
- Cost per query is 0 USD. Everything runs locally and free.

## Measured results

Golden set: 60 questions, 48 answerable, 12 unanswerable, frozen in
`eval/golden.json`. Full detail in `eval/REPORT.md`.

| Mode | Hit rate at 5 | MRR | Keyword accuracy | Citation correctness | Abstention |
|---|---|---|---|---|---|
| bm25 | 1.0 | 0.9896 | 0.9479 | 0.9792 | 1.0 |
| hybrid | 1.0 | 0.9896 | 0.9375 | 1.0 | 1.0 |
| hybrid_rerank | 1.0 | 0.9896 | 0.9375 | 1.0 | 1.0 |

Latency, hybrid_rerank, local tiny index: p50 about 2 ms, p95 about 2.2 ms.
15 tests pass.

Honest read: hybrid and hybrid_rerank tie on this small clean corpus, so
reranking earns nothing measurable here yet. Perfect hit rate says more
about a small clean demo corpus with questions written from the documents
than about production robustness. Paraphrase heavy questions are the known
weak spot. These numbers must be quoted with that context.

## Run it

```bash
python3 -m unittest discover -s tests -v   # 15 tests, stdlib only
python3 eval/run_eval.py                   # writes eval/results.json, eval/REPORT.md
python3 app.py                             # http://127.0.0.1:8000
```

Optional FastAPI mode:

```bash
pip install -r requirements.txt
uvicorn app:app --port 8000
```

Docker:

```bash
docker build -t rag-assistant-eval .
docker run -p 8000:8000 rag-assistant-eval
```

## API examples

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/documents
curl http://127.0.0.1:8000/eval/summary
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Why does a Redis Lua script remove rate limiter races?"}'
```

Response includes the answer, refused flag, citations, per chunk evidence
scores for BM25, vector, hybrid and rerank, the refusal gate values,
latency in milliseconds, and cost.

## Resume bullets, real numbers only

- Built a RAG assistant in Python with hybrid BM25 plus TF-IDF vector
  retrieval, reciprocal rank fusion, a feature reranker, extractive answers
  with per sentence citations, and a refusal gate for weak evidence.
- Built a 60 question golden evaluation harness, 48 answerable and 12
  unanswerable, measuring hit rate at 5, MRR, answer keyword accuracy,
  citation correctness, abstention accuracy, latency, and cost per query,
  with BM25 only, hybrid, and rerank ablations gated in CI.
- On the bundled 14 document demo corpus: hit rate at 5 of 1.0, MRR 0.99,
  citation correctness 1.0, abstention 1.0, p95 latency about 2.2 ms
  locally, zero paid API cost. Small clean corpus, quoted with context.

## Limits and next steps

- Replace TF-IDF vectors with a real embedding model through the
  `EmbeddingModel` interface, then rerun the same golden set.
- Grow the corpus with real messy documents and paraphrase heavy questions.
- Add a cross encoder reranker and check whether it beats the feature
  reranker on the harder set before claiming it helps.
- Move vectors to pgvector when corpus size makes exact scan slow.
