# Document Chunking for RAG

## Why chunk

Chunking splits documents into smaller passages so retrieval can return the exact part that answers a question. Whole documents waste context window space and dilute relevance scores. Chunks that are too small lose the surrounding context needed to understand a fact.

## Overlap

Chunk overlap repeats a small part of the previous chunk at the start of the next chunk. Overlap protects facts that sit on a chunk boundary from being split in half. Too much overlap bloats the index and returns near duplicate chunks.

## Metadata

Every chunk should carry metadata such as document id, title, section, and source. Metadata powers citations, filtering by document, and debugging why a chunk was retrieved. Without chunk metadata, citation correctness cannot be evaluated.
