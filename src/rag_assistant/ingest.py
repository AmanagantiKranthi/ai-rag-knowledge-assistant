"""Idempotent ingestion: only new or changed files are embedded; deleted files are pruned."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from .documents import chunk_document, discover, load_document
from .providers import Embedder
from .store import VectorStore


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    skipped_empty: list[str] = field(default_factory=list)  # e.g. scanned PDFs without a text layer
    chunks_written: int = 0

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def ingest_directory(
    docs_dir: Path,
    store: VectorStore,
    embedder: Embedder,
    chunk_size: int,
    chunk_overlap: int,
    prune: bool = True,
    batch_size: int = 64,
) -> IngestReport:
    report = IngestReport()
    known = store.document_hashes()
    seen: set[str] = set()

    for path in discover(docs_dir):
        document = load_document(path, docs_dir)
        seen.add(document.source)
        if known.get(document.source) == document.sha256:
            report.unchanged.append(document.source)
            continue
        chunks = chunk_document(document, chunk_size, chunk_overlap)
        if not chunks:
            report.skipped_empty.append(document.source)
            continue
        embeddings: list[list[float]] = []
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            embeddings.extend(embedder.embed_documents([c.content for c in batch]))
        store.replace_document(document.source, document.sha256, chunks, embeddings)
        (report.updated if document.source in known else report.added).append(document.source)
        report.chunks_written += len(chunks)

    if prune:
        report.removed = sorted(set(known) - seen)
        store.delete_documents(report.removed)
    return report
