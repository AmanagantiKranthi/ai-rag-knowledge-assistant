# Real-embedding vector retrieval evaluation

Generated: 2026-12-19

Embedding model: `nomic-embed-text` (768 dimensions)
Embedding model digest: `0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f`
Chat model: not run
Corpus: 6 documents, 12 chunks; 30 golden questions
Embedding batch size: 4
Chunking: repository Markdown-aware splitter, size 900, overlap 150; k = 4
Retrieval: exact cosine similarity in memory; vector-only mode.
This measures the real embedding model with the repository's chunker and metrics. It does not measure PostgreSQL HNSW, PostgreSQL full-text search or hybrid RRF.
Suggested threshold selected from this same 30-question set (in-sample; not a held-out result).

## nomic-embed-text embeddings, vector retrieval

Mode `vector`, k = 4, 24 answerable + 6 unanswerable questions.

| Metric | Value |
| --- | --- |
| Hit@1 | 0.96 |
| Hit@4 | 0.96 |
| MRR | 0.96 |
| Answer-bearing passage in top 4 | 0.96 |
| Evidence gate (min_similarity 0.549): unanswerable refused | 0.67 |
| Evidence gate: answerable questions wrongly refused | 3 |
| Suggested min_similarity (balanced accuracy) | 0.549 (0.77) |

Retrieval misses: `q24`

