"""PostgreSQL + pgvector storage: documents, chunks, vector search and full-text search."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from .documents import Chunk


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    source: str
    page: int | None
    chunk_index: int
    content: str
    score: float  # cosine similarity for vector search, ts_rank_cd for keyword search


class SchemaMismatchError(RuntimeError):
    pass


class VectorStore:
    def __init__(self, database_url: str, dim: int) -> None:
        self.database_url = database_url
        self.dim = dim

    @contextmanager
    def connect(self) -> Iterator[psycopg.Connection[dict[str, Any]]]:
        with psycopg.connect(self.database_url, row_factory=dict_row) as conn:
            register_vector(conn)
            yield conn

    def init_schema(self) -> None:
        """Create the extension, tables and indexes; refuse to run against a table of another dimension."""
        with psycopg.connect(self.database_url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        with self.connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id          bigserial PRIMARY KEY,
                    source      text NOT NULL UNIQUE,
                    sha256      char(64) NOT NULL,
                    ingested_at timestamptz NOT NULL DEFAULT now()
                )"""
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    id          bigserial PRIMARY KEY,
                    document_id bigint NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index int NOT NULL,
                    page        int,
                    content     text NOT NULL,
                    embedding   vector({int(self.dim)}) NOT NULL,
                    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
                    UNIQUE (document_id, chunk_index)
                )"""
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv)")
            row = conn.execute(
                """SELECT atttypmod AS dim FROM pg_attribute
                   WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"""
            ).fetchone()
        if row is None or row["dim"] != self.dim:
            found = None if row is None else row["dim"]
            raise SchemaMismatchError(
                f"chunks.embedding has {found} dimensions but RAG_EMBED_DIM is {self.dim}; "
                "use a separate database or drop the tables to switch embedding models"
            )

    def document_hashes(self) -> dict[str, str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT source, sha256 FROM documents").fetchall()
        return {r["source"]: r["sha256"] for r in rows}

    def replace_document(
        self, source: str, sha256: str, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]
    ) -> None:
        """Insert or replace one document and all its chunks in a single transaction."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        with self.connect() as conn, conn.transaction():
            doc = conn.execute(
                """INSERT INTO documents (source, sha256) VALUES (%s, %s)
                   ON CONFLICT (source) DO UPDATE SET sha256 = EXCLUDED.sha256, ingested_at = now()
                   RETURNING id""",
                (source, sha256),
            ).fetchone()
            if doc is None:  # pragma: no cover - RETURNING always yields a row
                raise RuntimeError(f"upsert of {source} returned no id")
            conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc["id"],))
            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO chunks (document_id, chunk_index, page, content, embedding)
                       VALUES (%s, %s, %s, %s, %s::vector)""",
                    [
                        (doc["id"], c.chunk_index, c.page, c.content, list(e))
                        for c, e in zip(chunks, embeddings, strict=True)
                    ],
                )

    def delete_documents(self, sources: Sequence[str]) -> int:
        if not sources:
            return 0
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE source = ANY(%s)", (list(sources),))
            return cur.rowcount

    def vector_search(self, embedding: Sequence[float], k: int) -> list[Hit]:
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT c.id, d.source, c.page, c.chunk_index, c.content,
                          1 - (c.embedding <=> %(e)s::vector) AS score
                   FROM chunks c JOIN documents d ON d.id = c.document_id
                   ORDER BY c.embedding <=> %(e)s::vector, c.id
                   LIMIT %(k)s""",
                {"e": list(embedding), "k": k},
            ).fetchall()
        return [_hit(r) for r in rows]

    def keyword_search(self, query: str, k: int) -> list[Hit]:
        """Full-text search with OR semantics over the query's stemmed words, ranked by ts_rank_cd."""
        with self.connect() as conn:
            rows = conn.execute(
                """WITH q AS (
                       -- each stemmed word quoted, joined with OR; stemming happened once, so use 'simple'
                       SELECT to_tsquery('simple', array_to_string(ARRAY(
                                  SELECT quote_literal(lexeme)
                                  FROM unnest(tsvector_to_array(to_tsvector('english', %(q)s))) AS lexeme
                              ), ' | ')) AS q
                   )
                   SELECT c.id, d.source, c.page, c.chunk_index, c.content, ts_rank_cd(c.tsv, q.q) AS score
                   FROM chunks c JOIN documents d ON d.id = c.document_id, q
                   WHERE q.q IS NOT NULL AND c.tsv @@ q.q
                   ORDER BY score DESC, c.id
                   LIMIT %(k)s""",
                {"q": query, "k": k},
            ).fetchall()
        return [_hit(r) for r in rows]

    def list_sources(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            return conn.execute(
                """SELECT d.source, d.sha256, d.ingested_at, count(c.id)::int AS chunks
                   FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
                   GROUP BY d.id ORDER BY d.source"""
            ).fetchall()

    def stats(self) -> dict[str, int]:
        with self.connect() as conn:
            row = conn.execute(
                """SELECT (SELECT count(*) FROM documents)::int AS documents,
                          (SELECT count(*) FROM chunks)::int AS chunks"""
            ).fetchone()
        if row is None:  # pragma: no cover - aggregate queries always return a row
            raise RuntimeError("stats query returned no row")
        return {"documents": row["documents"], "chunks": row["chunks"]}

    def clear(self) -> None:
        with self.connect() as conn:
            conn.execute("TRUNCATE documents, chunks RESTART IDENTITY CASCADE")


def _hit(row: dict[str, Any]) -> Hit:
    return Hit(
        chunk_id=row["id"],
        source=row["source"],
        page=row["page"],
        chunk_index=row["chunk_index"],
        content=row["content"],
        score=float(row["score"]),
    )
