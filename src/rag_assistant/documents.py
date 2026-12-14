"""Discover, load and chunk source documents (PDF, TXT, Markdown)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

SUPPORTED_SUFFIXES = frozenset({".pdf", ".txt", ".md"})


@dataclass(frozen=True)
class LoadedDocument:
    source: str  # path relative to the documents folder, POSIX style
    sha256: str  # hash of the file bytes: unchanged files are skipped on re-ingest
    pages: list[tuple[int | None, str]]  # (1-based page number for PDFs, else None; text)


@dataclass(frozen=True)
class Chunk:
    source: str
    chunk_index: int
    page: int | None
    content: str


def discover(docs_dir: Path) -> list[Path]:
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Documents folder not found: {docs_dir}")
    return sorted(p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)


def load_document(path: Path, docs_dir: Path) -> LoadedDocument:
    data = path.read_bytes()
    source = path.relative_to(docs_dir).as_posix()
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(path)
        pages: list[tuple[int | None, str]] = [
            (number, page.extract_text() or "") for number, page in enumerate(reader.pages, start=1)
        ]
    else:
        pages = [(None, data.decode("utf-8", errors="replace"))]
    return LoadedDocument(source=source, sha256=hashlib.sha256(data).hexdigest(), pages=pages)


def chunk_document(document: LoadedDocument, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    if document.source.lower().endswith(".md"):  # prefer breaking at headings
        splitter = RecursiveCharacterTextSplitter.from_language(
            Language.MARKDOWN, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
    else:
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[Chunk] = []
    for page, text in document.pages:
        for piece in splitter.split_text(text):
            if piece.strip():
                chunks.append(Chunk(document.source, len(chunks), page, piece.strip()))
    return chunks
