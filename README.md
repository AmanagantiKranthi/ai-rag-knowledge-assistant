# RAG Knowledge Assistant

[![CI](https://github.com/AmanagantiKranthi/ai-rag-knowledge-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/AmanagantiKranthi/ai-rag-knowledge-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-3776AB?style=flat-square)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)

Question answering over your own documents that cites its sources and refuses when the documents do not contain the answer.
Everything runs locally: PostgreSQL with pgvector for storage and search, Ollama for embeddings and generation.

- **Hybrid retrieval**: pgvector cosine search (HNSW index) and PostgreSQL full-text search, merged with reciprocal rank fusion.
- **Grounded answers**: a LangGraph flow that answers only from numbered passages, cites them as `[n]`, and refuses without calling the model when retrieval finds nothing close enough.
- **Three interfaces**: a REST API (FastAPI), an MCP server for AI clients, and a `rag` command line.
- **Measured, not assumed**: an evaluation harness with a golden question set, including questions the corpus cannot answer.
- **Incremental ingestion**: unchanged files are skipped by content hash; edited files are re-indexed and deleted files are removed.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        F[PDF / TXT / MD files] --> L[Load + SHA-256] --> C[Chunk<br/>heading-aware] --> E[Embed<br/>Ollama]
    end
    E --> PG[(PostgreSQL<br/>pgvector HNSW<br/>+ full-text GIN)]

    subgraph Ask[Ask - LangGraph]
        Q[Question] --> R[Retrieve<br/>vector + keyword<br/>RRF fusion]
        R --> G{Close enough<br/>evidence?}
        G -- yes --> A[Generate with Ollama<br/>cite passages as n]
        G -- no --> X[Refuse]
    end
    PG <--> R

    API[FastAPI] --> Ask
    MCP[MCP server] --> Ask
    CLI[rag CLI] --> Ask
```

| Component | Choice | Why |
| --- | --- | --- |
| Vector store | PostgreSQL + pgvector | One database for vectors, text search, metadata and transactions; no separate vector service to run |
| Keyword search | PostgreSQL full-text (`tsvector`, GIN) | Catches exact terms, codes and numbers that embeddings blur |
| Fusion | Reciprocal rank fusion (k = 60) | Combines rankings without calibrating two different score scales |
| Orchestration | LangGraph | The refuse-or-generate decision is an explicit, testable graph edge |
| Models | Ollama (`nomic-embed-text`, `llama3.2`) | Local, free, no data leaves the machine |

## Quick start (Docker)

```bash
cp .env.example .env
docker compose up -d                                  # PostgreSQL + pgvector, Ollama, API
docker compose exec ollama ollama pull nomic-embed-text
docker compose exec ollama ollama pull llama3.2

cp your-files/*.pdf documents/                        # or try the sample corpus: cp eval/corpus/*.md documents/
curl -X POST localhost:8000/ingest
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"query": "How many days of annual leave do full-time employees get?"}'
```

Interactive API docs: <http://localhost:8000/docs>.

## Local development

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.lock && pip install --no-deps -e .
docker compose up -d db                               # or any PostgreSQL with the pgvector extension

rag init-db
rag ingest
rag search "expense claim deadline" --mode hybrid
rag ask "Can I fly business class?"
rag serve                                              # REST API on http://127.0.0.1:8000
```

Settings come from environment variables with the `RAG_` prefix or a `.env` file; see [`.env.example`](.env.example).
`RAG_EMBEDDING_BACKEND=hashing` swaps Ollama for a deterministic offline embedder, used by tests and CI.

## REST API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Database status and document/chunk counts |
| `GET` | `/sources` | Indexed documents with chunk counts |
| `POST` | `/ingest` | Re-index the configured documents folder (paths cannot be supplied by callers) |
| `POST` | `/search` | `{query, k, mode}` → ranked passages with similarity and per-retriever ranks |
| `POST` | `/ask` | `{query, k, mode}` → answer, `refused` flag, citations, passages, timings |

`mode` is `hybrid` (default), `vector` or `keyword`. If Ollama is unreachable or a model is not pulled, the API returns `503` with the reason.

## MCP server

`rag mcp` runs a stdio MCP server with three tools: `search_knowledge`, `ask` and `list_sources`. For example, in Claude Desktop's `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "knowledge-base": {
      "command": "/path/to/.venv/bin/rag",
      "args": ["mcp"],
      "env": { "RAG_DATABASE_URL": "postgresql://rag:rag@localhost:5432/rag" }
    }
  }
}
```

## Evaluation

`eval/corpus` is a small, fictional company handbook (6 documents). `eval/golden.jsonl` has 30 questions:
16 phrased like the source text, 8 paraphrased to need semantic matching, and 6 that the corpus cannot answer.

```bash
RAG_DOCS_DIR=eval/corpus rag ingest
rag eval --mode hybrid                 # retrieval metrics + suggested refusal threshold
rag eval --mode hybrid --answers       # also generates answers and scores them
```

| Metric | Meaning |
| --- | --- |
| Hit@1, Hit@k, MRR | Did a passage from the right document rank first / in the top k, and how high |
| Answer-bearing passage in top k | Stricter: a retrieved passage contains the expected answer text |
| Evidence gate | Share of unanswerable questions refused before the model is called, and answerable ones wrongly refused |
| Suggested `min_similarity` | The threshold that best separates answerable from unanswerable questions for the embedder in use |
| End-to-end answer accuracy | With `--answers`: the answer contains the expected facts, or the model correctly refused |

### Results so far

Offline baseline with the hashing embedder (no neural model), k = 4. Full report: [`eval/baseline_hashing.md`](eval/baseline_hashing.md).

| Retrieval | Hit@1 | Hit@4 | MRR |
| --- | --- | --- | --- |
| Keyword only | 0.67 | 0.96 | 0.79 |
| Vector only (hashing) | 0.75 | 0.88 | 0.79 |
| Vector only (nomic-embed-text, exact in-memory) | 0.96 | 0.96 | 0.96 |
| **Hybrid (RRF)** | **0.79** | **0.96** | **0.85** |

What this shows:

- Fusion ranks the right document first more often than either retriever alone, as Hit@1 and MRR show.
- The paraphrased questions are where word-overlap methods fail. One example is q24, which asks how much is paid back for driving your own car.
- The hashing embedder cannot tell answerable from unanswerable questions: its similarity scores overlap. A meaning-aware refusal threshold therefore needs real embeddings.
- On this small question set, real embeddings improve vector-only ranking over the hashing vector baseline; the detailed run and its limits are below.

The `min_similarity` default (0.35) is a starting point, not a calibrated value.

#### Real-embedding vector run

The [full report](eval/results/nomic_embed_text_vector.md), [per-question results](eval/results/nomic_embed_text_vector.json) and [reproduction script](eval/real_embedding_vector.py) use `nomic-embed-text` (digest `0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f`) on the same 6-document corpus and 30-question golden set. It reuses the project Markdown chunker and computes exact cosine ranking in memory.

Hit@1, Hit@4 and MRR are all 0.96; q24 remains the one retrieval miss. The suggested `min_similarity` of 0.549 was selected from this same question set (in-sample): the evidence gate refused 4/6 unanswerable questions and wrongly refused 3/24 answerable questions. This is not a held-out estimate.

This run measures vector-only retrieval. It does not measure PostgreSQL HNSW, PostgreSQL full-text search, hybrid RRF or generated answer accuracy. Those results remain unmeasured.

### Limitations

- The evaluation corpus is small. With 6 documents, document-level Hit@4 is easy, so Hit@1, MRR and the answer-bearing metric are the more informative numbers.
- Ranking is fusion-based. There is no cross-encoder reranker.
- PDFs need a text layer. Scanned PDFs are reported as `skipped_empty` and are not run through OCR.
- There is no authentication. Bind the API to localhost, as the compose file does, or put it behind a gateway.

## Quality gates

Every push and pull request runs the [CI workflow](.github/workflows/ci.yml):

- `ruff` lint and format check, `mypy --strict`, and a `pip-audit` of the pinned lockfile
- `pytest` on Python 3.11 and 3.13 against a real pgvector service, with at least 90% coverage required
  - Covers ingestion, retrieval, the answer graph, the REST API and the MCP tools
  - The model is replaced by a scripted fake, so tests are deterministic
- The offline evaluation baseline, written to the job summary
- A Docker image build, started against pgvector and exercised over HTTP

Dependencies are pinned in `requirements.lock` / `requirements-dev.lock` (generated with `uv pip compile`), and Dependabot proposes weekly updates.

## Project structure

```text
src/rag_assistant/
  config.py        settings (RAG_* environment variables)
  providers.py     Ollama and offline hashing embedders, Ollama chat
  documents.py     discovery, PDF/text loading, heading-aware chunking
  store.py         pgvector schema, vector and full-text search
  retrieval.py     hybrid retrieval, reciprocal rank fusion, evidence gate
  pipeline.py      LangGraph answer graph, prompt, citation parsing
  ingest.py        incremental ingestion
  evaluation.py    golden-set metrics and threshold calibration
  api.py           FastAPI app
  mcp_server.py    MCP tools
  cli.py           rag command
eval/              fictional corpus, golden questions, baseline report
tests/             unit tests and pgvector integration tests
```

## Responsible use

- Use only documents you are authorised to process.
- Do not index confidential company or customer material in a personal portfolio.
- Answers are model-generated and can be wrong. Check important claims against the cited passages.
- This is a local portfolio project, not a production security boundary.

## Licence

[MIT](LICENSE). Dependencies and models remain the property of their authors and are used under their own licences.

