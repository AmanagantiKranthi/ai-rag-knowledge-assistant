"""Shared fixtures. Database tests need TEST_DATABASE_URL pointing at a disposable PostgreSQL database
with the pgvector extension available; its documents/chunks tables are dropped and recreated."""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

from rag_assistant.config import Settings
from rag_assistant.providers import HashingEmbedder
from rag_assistant.services import Services, build_services

CORPUS = Path(__file__).resolve().parents[1] / "eval" / "corpus"
GOLDEN = Path(__file__).resolve().parents[1] / "eval" / "golden.jsonl"
DIM = 768


class FakeChat:
    """Records prompts and returns a scripted reply, so the pipeline is tested without an LLM."""

    def __init__(self, reply: str = "Full-time employees get 25 days of annual leave [1].") -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


@pytest.fixture(scope="session")
def database_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        if os.environ.get("RAG_REQUIRE_DB") == "1":
            pytest.fail("TEST_DATABASE_URL is required (RAG_REQUIRE_DB=1)")
        pytest.skip("TEST_DATABASE_URL not set")
    return url


def _drop_tables(url: str) -> None:
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, documents")


@pytest.fixture
def docs_dir(tmp_path: Path) -> Path:
    target = tmp_path / "docs"
    shutil.copytree(CORPUS, target)
    return target


@pytest.fixture
def settings(database_url: str, docs_dir: Path) -> Settings:
    return Settings(
        database_url=database_url,
        docs_dir=docs_dir,
        embedding_backend="hashing",
        embed_dim=DIM,
        min_similarity=0.05,
        _env_file=None,
    )


@pytest.fixture
def chat() -> FakeChat:
    return FakeChat()


@pytest.fixture
def services(settings: Settings, chat: FakeChat) -> Iterator[Services]:
    _drop_tables(settings.database_url)
    svc = build_services(settings, embedder=HashingEmbedder(DIM), chat=chat)
    svc.store.init_schema()
    yield svc
    _drop_tables(settings.database_url)


@pytest.fixture
def indexed(services: Services) -> Services:
    services.ingest()
    return services
