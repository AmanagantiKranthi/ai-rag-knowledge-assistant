"""Wires settings into the store, retriever and answerer. Tests pass their own providers instead."""

from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .ingest import IngestReport, ingest_directory
from .pipeline import Answerer
from .providers import ChatModel, Embedder, build_chat, build_embedder
from .retrieval import Retriever
from .store import VectorStore


@dataclass
class Services:
    settings: Settings
    store: VectorStore
    embedder: Embedder
    retriever: Retriever
    answerer: Answerer

    def ingest(self, prune: bool = True) -> IngestReport:
        return ingest_directory(
            self.settings.docs_dir,
            self.store,
            self.embedder,
            self.settings.chunk_size,
            self.settings.chunk_overlap,
            prune=prune,
        )


def build_services(settings: Settings, embedder: Embedder | None = None, chat: ChatModel | None = None) -> Services:
    embedder = embedder or build_embedder(settings)
    if embedder.dim != settings.embed_dim:
        raise ValueError(f"Embedder dimension {embedder.dim} does not match RAG_EMBED_DIM={settings.embed_dim}")
    store = VectorStore(settings.database_url, settings.embed_dim)
    retriever = Retriever(store, embedder, settings.candidate_k, settings.rrf_k)
    answerer = Answerer(retriever, chat or build_chat(settings), settings.min_similarity)
    return Services(settings, store, embedder, retriever, answerer)
