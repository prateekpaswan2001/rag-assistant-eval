# Vector Embeddings for Search

## What embeddings are

An embedding maps text to a dense vector of numbers so that similar meanings land near each other in vector space. Cosine similarity measures the angle between two vectors and is the common score for embedding search. Embedding search can match a question to a passage even when they use different words.

## Sparse versus dense

TF-IDF vectors are sparse vectors over a vocabulary, with one dimension per term. Neural embeddings are dense vectors learned from data, with dimensions that do not map to single words. Sparse vectors are cheap and explainable, while dense embeddings usually capture meaning and synonyms better.

## Indexing vectors

Vector search at scale uses approximate nearest neighbour indexes such as HNSW graphs. HNSW trades a small recall loss for much faster search than scanning every vector. For a small corpus, exact cosine search over all vectors is simple, correct, and fast enough.
