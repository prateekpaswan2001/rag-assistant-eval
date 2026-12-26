# Reranking Retrieved Chunks

## Two stage retrieval

Reranking is a second stage that reorders a short candidate list from first stage retrieval. First stage retrieval is fast and broad, returning maybe fifty candidates. The reranker is slower and more precise, scoring each candidate against the full question.

## Cross encoders

A cross encoder reads the question and a candidate passage together and outputs one relevance score. Cross encoders are usually more accurate than comparing separate embeddings. The cost is latency, because every candidate needs its own model call.

## Feature rerankers

A feature reranker combines simple signals such as term coverage, title match, section match, and exact phrase match. Feature rerankers are cheap, explainable, and need no model download. They are weaker than cross encoders on paraphrase heavy questions.
