# Hybrid Search and Rank Fusion

## Why hybrid

Hybrid search combines keyword search and vector search because each fails differently. Keyword search wins on exact identifiers and rare terms. Vector search wins on paraphrases and synonyms. Combining both signals usually beats either signal alone on mixed question sets.

## Reciprocal rank fusion

Reciprocal rank fusion merges two ranked lists using rank positions instead of raw scores. Each document gets a score of one divided by sixty plus its rank in each list, summed across lists. Rank fusion avoids the problem that BM25 scores and cosine scores live on different scales.

## Tuning weights

Hybrid weights should be tuned on a labelled evaluation set, not guessed. A support corpus full of error codes may weight BM25 higher. A question answering corpus with paraphrased questions may weight vectors higher. The evaluation harness should report each signal alone and combined.
