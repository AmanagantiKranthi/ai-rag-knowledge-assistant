"""Evaluate real Ollama embeddings with exact in-memory cosine retrieval.

This reuses the repository's document loading, Markdown chunking, embedder,
retriever and evaluation metrics. The vector store is in memory so the benchmark
can run without PostgreSQL; it does not measure PostgreSQL HNSW or hybrid RRF.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Sequence

from ollama import Client

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_assistant.documents import Chunk, chunk_document, discover, load_document
from rag_assistant.evaluation import evaluate, load_golden, to_markdown
from rag_assistant.pipeline import Answerer
from rag_assistant.providers import OllamaChat, OllamaEmbedder
from rag_assistant.retrieval import Retriever
from rag_assistant.store import Hit


class InMemoryVectorStore:
    """Small exact-cosine store implementing the VectorStore retrieval surface."""

    def __init__(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        self.chunks = chunks
        self.embeddings = embeddings

    def vector_search(self, embedding: Sequence[float], k: int) -> list[Hit]:
        hits = []
        for index, (chunk, stored) in enumerate(zip(self.chunks, self.embeddings, strict=True), start=1):
            hits.append(
                Hit(
                    chunk_id=index,
                    source=chunk.source,
                    page=chunk.page,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    score=_cosine_similarity(embedding, stored),
                )
            )
        return sorted(hits, key=lambda hit: (-hit.score, hit.chunk_id))[:k]

    def keyword_search(self, query: str, k: int) -> list[Hit]:
        raise NotImplementedError("This benchmark measures vector-only retrieval.")


class CachedQueryEmbedder:
    """Use precomputed query vectors so answer evaluation does not embed twice."""

    def __init__(self, embeddings: dict[str, list[float]]) -> None:
        self.embeddings = embeddings

    def embed_query(self, text: str) -> list[float]:
        return self.embeddings[text]


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError(f"Vector dimensions differ: {len(left)} != {len(right)}")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / (left_norm * right_norm)


def _model_digest(model_name: str, base_url: str) -> str | None:
    try:
        models = Client(host=base_url).list().models
    except Exception:
        return None
    for model in models:
        if model.model == model_name or model.model == f"{model_name}:latest":
            return model.digest
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-dir", type=Path, default=Path("eval/corpus"))
    parser.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    parser.add_argument("--embedding-model", default="nomic-embed-text")
    parser.add_argument("--embedding-dim", type=int, default=768)
    parser.add_argument("--embedding-batch-size", type=int, default=4)
    parser.add_argument("--chat-model", default="qwen2.5:3b")
    parser.add_argument("--ollama-base-url", default="http://localhost:11434")
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--min-similarity", type=float, default=0.35)
    parser.add_argument("--answers", action="store_true", help="also evaluate generated answers and refusals")
    parser.add_argument("--report", type=Path, default=Path("eval/results/nomic_embed_text_vector.md"))
    parser.add_argument("--json", type=Path, default=Path("eval/results/nomic_embed_text_vector.json"))
    args = parser.parse_args()

    documents = [load_document(path, args.docs_dir) for path in discover(args.docs_dir)]
    chunks = [
        chunk
        for document in documents
        for chunk in chunk_document(document, chunk_size=900, chunk_overlap=150)
    ]
    if not chunks:
        raise SystemExit(f"No chunks found under {args.docs_dir}")

    embedder = OllamaEmbedder(args.embedding_model, args.ollama_base_url, args.embedding_dim)
    texts = [chunk.content for chunk in chunks]
    embeddings = [
        vector
        for start in range(0, len(texts), args.embedding_batch_size)
        for vector in embedder.embed_documents(texts[start : start + args.embedding_batch_size])
    ]
    store = InMemoryVectorStore(chunks, embeddings)
    items = load_golden(args.golden)
    questions = [item.question for item in items]
    question_vectors = [
        vector
        for start in range(0, len(questions), args.embedding_batch_size)
        for vector in embedder.embed_documents(questions[start : start + args.embedding_batch_size])
    ]
    cached_embedder = CachedQueryEmbedder(dict(zip(questions, question_vectors, strict=True)))
    retriever = Retriever(store, cached_embedder, candidate_k=min(20, len(chunks)), rrf_k=60)

    initial = evaluate(items, retriever, args.k, args.min_similarity, mode="vector")
    threshold = (
        initial.suggested_min_similarity
        if initial.suggested_min_similarity is not None
        else args.min_similarity
    )
    answerer = Answerer(retriever, OllamaChat(args.chat_model, args.ollama_base_url), threshold) if args.answers else None
    summary = evaluate(items, retriever, args.k, threshold, mode="vector", answerer=answerer)

    generated = datetime.now(UTC).date().isoformat()
    digest = _model_digest(args.embedding_model, args.ollama_base_url)
    calibration_note = (
        "Suggested threshold selected from this same 30-question set (in-sample; not a held-out result)."
        if initial.suggested_min_similarity is not None
        else "The suggested threshold was unavailable; the configured default was used."
    )
    lines = [
        "# Real-embedding vector retrieval evaluation",
        "",
        f"Generated: {generated}",
        "",
        f"Embedding model: `{args.embedding_model}` ({args.embedding_dim} dimensions)",
        f"Embedding model digest: `{digest}`" if digest else "Embedding model digest: not returned by Ollama",
        f"Chat model: `{args.chat_model}`" if args.answers else "Chat model: not run",
        f"Corpus: {len(documents)} documents, {len(chunks)} chunks; {len(items)} golden questions",
        f"Embedding batch size: {args.embedding_batch_size}",
        f"Chunking: repository Markdown-aware splitter, size 900, overlap 150; k = {args.k}",
        "Retrieval: exact cosine similarity in memory; vector-only mode.",
        "This measures the real embedding model with the repository's chunker and metrics. "
        "It does not measure PostgreSQL HNSW, PostgreSQL full-text search or hybrid RRF.",
        calibration_note,
        "",
        to_markdown(summary, f"{args.embedding_model} embeddings, vector retrieval"),
    ]
    if args.answers:
        answerable_results = [result for result in summary.results if result.answerable]
        unanswerable_results = [result for result in summary.results if not result.answerable]
        correct_refusal = sum(result.refused is (not result.answerable) for result in summary.results)
        unanswerable_refusals = sum(bool(result.refused) for result in unanswerable_results)
        answerable_false_refusals = sum(bool(result.refused) for result in answerable_results)
        lines += [
            "",
            "### Generated answer and refusal results",
            "",
            "| Metric | Result |",
            "| --- | --- |",
            f"| End-to-end answer accuracy (must-include terms or correct refusal) | {summary.answer_accuracy:.2f} |",
            f"| Correct refusal classification, all questions | {correct_refusal}/{len(summary.results)} |",
            f"| Unanswerable questions refused | {unanswerable_refusals}/{len(unanswerable_results)} |",
            f"| Answerable questions wrongly refused | {answerable_false_refusals}/{len(answerable_results)} |",
        ]
    report = "\n".join(lines)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps([result.__dict__ for result in summary.results], indent=2), encoding="utf-8")
    print(report)
    print(f"Per-question results: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

