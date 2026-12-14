"""Provider selection, the Ollama wrappers (client faked) and the command line."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import rag_assistant.providers as providers
from rag_assistant.cli import main
from rag_assistant.config import Settings, get_settings
from rag_assistant.evaluation import EvalSummary, QuestionResult, to_markdown
from rag_assistant.services import build_services

from .conftest import CORPUS, DIM


class FakeOllamaEmbeddings:
    def __init__(self, model: str, base_url: str) -> None:
        self.model, self.base_url, self.size = model, base_url, 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.5] * self.size for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.5] * self.size


class FakeChatOllama:
    def __init__(self, model: str, base_url: str, temperature: float) -> None:
        self.temperature = temperature
        self.messages: list[Any] = []

    def invoke(self, messages: list[Any]) -> Any:
        self.messages = messages
        return type("Reply", (), {"content": "  The answer [1].  "})()


@pytest.fixture
def fake_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    import langchain_ollama

    monkeypatch.setattr(langchain_ollama, "OllamaEmbeddings", FakeOllamaEmbeddings)
    monkeypatch.setattr(langchain_ollama, "ChatOllama", FakeChatOllama)


def _settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_ollama_embedder_checks_dimensions(fake_ollama: None) -> None:
    embedder = providers.OllamaEmbedder("nomic-embed-text", "http://ollama:11434", dim=4)
    assert embedder.embed_query("q") == [0.5] * 4
    assert len(embedder.embed_documents(["a", "b"])) == 2
    wrong = providers.OllamaEmbedder("nomic-embed-text", "http://ollama:11434", dim=8)
    with pytest.raises(ValueError, match="returned 4 dimensions"):
        wrong.embed_query("q")


def test_ollama_chat_sends_system_and_user_messages(fake_ollama: None) -> None:
    chat = providers.OllamaChat("llama3.2", "http://ollama:11434")
    assert chat.complete("rules", "question") == "The answer [1]."
    client: Any = chat._client
    assert client.temperature == 0
    assert [type(m).__name__ for m in client.messages] == ["SystemMessage", "HumanMessage"]


def test_unreachable_ollama_raises_a_clear_error() -> None:
    chat = providers.OllamaChat("llama3.2", "http://127.0.0.1:9")
    with pytest.raises(providers.ModelUnavailableError, match="ollama pull llama3.2"):
        chat.complete("rules", "question")
    embedder = providers.OllamaEmbedder("nomic-embed-text", "http://127.0.0.1:9", dim=768)
    with pytest.raises(providers.ModelUnavailableError, match="Embedding model 'nomic-embed-text'"):
        embedder.embed_query("q")


def test_backend_selection(fake_ollama: None) -> None:
    assert isinstance(providers.build_embedder(_settings(embedding_backend="hashing")), providers.HashingEmbedder)
    assert isinstance(providers.build_embedder(_settings(embedding_backend="ollama")), providers.OllamaEmbedder)
    assert isinstance(providers.build_chat(_settings()), providers.OllamaChat)


def test_services_reject_mismatched_embedder() -> None:
    with pytest.raises(ValueError, match="does not match"):
        build_services(_settings(embed_dim=768), embedder=providers.HashingEmbedder(128))


def test_markdown_report_lists_misses_and_calibration() -> None:
    miss = QuestionResult("q9", "q", True, ["b.md"], None, None, 0.2, True)
    summary = EvalSummary(
        "hybrid", 4, 1, 1, 0, 0.0, 0.0, 0.0, 0.0, 1.0, 0, 0.35, 0.3, 0.75, answer_accuracy=0.5, results=[miss]
    )
    report = to_markdown(summary, "Baseline")
    assert report.startswith("## Baseline")
    assert "| Suggested min_similarity (balanced accuracy) | 0.3 (0.75) |" in report
    assert "| End-to-end answer accuracy | 0.50 |" in report
    assert "Retrieval misses: `q9`" in report


@pytest.mark.db
def test_cli_end_to_end(
    database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import psycopg

    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, documents")
    for key, value in {
        "RAG_DATABASE_URL": database_url,
        "RAG_DOCS_DIR": str(CORPUS),
        "RAG_EMBEDDING_BACKEND": "hashing",
        "RAG_EMBED_DIM": str(DIM),
    }.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    try:
        assert main(["init-db"]) == 0
        assert main(["ingest"]) == 0
        assert '"chunks_written"' in capsys.readouterr().out
        assert main(["search", "hotel cap per night", "-k", "1"]) == 0
        assert "expense_policy.md" in capsys.readouterr().out
        report = tmp_path / "results.json"
        golden = CORPUS.parent / "golden.jsonl"
        assert main(["eval", "--golden", str(golden), "--label", "CLI run", "--json", str(report)]) == 0
        assert "## CLI run" in capsys.readouterr().out
        assert report.read_text(encoding="utf-8").startswith("[")
    finally:
        get_settings.cache_clear()
        with psycopg.connect(database_url, autocommit=True) as conn:
            conn.execute("DROP TABLE IF EXISTS chunks, documents")
