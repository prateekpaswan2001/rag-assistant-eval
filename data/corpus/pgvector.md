# PostgreSQL and pgvector

## Vector column

pgvector adds a vector column type to PostgreSQL so embeddings live next to relational data. Queries can filter by metadata columns and rank by vector distance in one SQL statement. Keeping vectors in Postgres avoids running a separate vector database for small and medium corpora.

## Distance operators

pgvector supports cosine distance, inner product, and L2 distance operators. Cosine distance is the usual choice for text embeddings. The operator must match how the embedding model was trained, or ranking quality drops.

## HNSW index

An HNSW index in pgvector speeds up approximate nearest neighbour search over large vector tables. Index build parameters trade build time and memory against recall. Small tables often search faster with exact scan than with an approximate index.
