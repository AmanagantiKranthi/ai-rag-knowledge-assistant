"""Integration tests against PostgreSQL + pgvector: storage, ingestion, retrieval, pipeline, API and MCP."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_assistant.api import create_app
from rag_assistant.evaluation import evaluate, load_golden
from rag_assistant.mcp_server import build_mcp_server
from rag_assistant.pipeline import REFUSAL, Answerer
from rag_assistant.providers import ModelUnavailableError
from rag_assistant.services import Services
from rag_assistant.store import SchemaMismatchError, VectorStore

from .conftest import DIM, GOLDEN, FakeChat

pytestmark = pytest.mark.db


# --- schema ---------------------------------------------------------------------------------------


def test_schema_is_idempotent(services: Services) -> None:
    services.store.init_schema()
    assert services.store.stats() == {"documents": 0, "chunks": 0}


def test_schema_refuses_a_different_embedding_dimension(services: Services) -> None:
    with pytest.raises(SchemaMismatchError, match=f"{DIM} dimensions"):
        VectorStore(services.store.database_url, DIM * 2).init_schema()


# --- ingestion ------------------------------------------------------------------------------------


def test_ingest_is_incremental(services: Services, docs_dir: Path) -> None:
    first = services.ingest()
    assert len(first.added) == 6 and first.chunks_written > 6

    second = services.ingest()
    assert second.added == [] and second.chunks_written == 0 and len(second.unchanged) == 6

    leave = docs_dir / "leave_policy.md"
    leave.write_text(leave.read_text(encoding="utf-8") + "\nSabbatical leave is 4 weeks after 5 years.\n")
    (docs_dir / "it_support_guide.md").unlink()
    (docs_dir / "empty.txt").write_text("   \n", encoding="utf-8")
    third = services.ingest()
    assert third.updated == ["leave_policy.md"]
    assert third.removed == ["it_support_guide.md"]
    assert third.skipped_empty == ["empty.txt"]

    sources = {row["source"]: row["chunks"] for row in services.store.list_sources()}
    assert "it_support_guide.md" not in sources
    assert services.store.stats()["chunks"] == sum(sources.values())
    hits = services.retriever.search("sabbatical", 1, "keyword")
    assert hits[0].source == "leave_policy.md"


def test_ingest_without_prune_keeps_deleted_files(services: Services, docs_dir: Path) -> None:
    services.ingest()
    (docs_dir / "onboarding_guide.md").unlink()
    report = services.ingest(prune=False)
    assert report.removed == []
    assert services.store.stats()["documents"] == 6


# --- retrieval ------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["hybrid", "vector", "keyword"])
def test_search_modes_find_the_right_document(indexed: Services, mode: str) -> None:
    hits = indexed.retriever.search("minimum password length characters", 3, mode)  # type: ignore[arg-type]
    assert hits[0].source == "information_security_policy.md"
    assert len(hits) <= 3


def test_vector_scores_are_cosine_similarities_in_descending_order(indexed: Services) -> None:
    hits = indexed.retriever.search("hotel cap per night", 5, "vector")
    scores = [h.similarity for h in hits]
    assert all(s is not None and -1.0 <= s <= 1.0 for s in scores)
    assert scores == sorted(scores, reverse=True)  # type: ignore[type-var]


@pytest.mark.parametrize("query", ["can't", "C++ O'Reilly & co | !", "what is the", "-- ; DROP TABLE chunks"])
def test_keyword_search_survives_awkward_queries(indexed: Services, query: str) -> None:
    indexed.retriever.search(query, 3, "keyword")
    indexed.retriever.search(query, 3, "hybrid")
    assert indexed.store.stats()["documents"] == 6


def test_stopword_only_query_returns_no_keyword_hits(indexed: Services) -> None:
    assert indexed.retriever.search("what is the", 3, "keyword") == []


# --- answer pipeline -----------------------------------------------------------------------------


def test_answer_with_citations(indexed: Services, chat: FakeChat) -> None:
    result = indexed.answerer.ask("How many days of paid annual leave do full-time employees get?")
    assert not result.refused
    assert result.citations and result.citations[0].number == 1
    assert result.citations[0].source == result.hits[0].source
    system, prompt = chat.calls[0]
    assert "only the numbered context" in system
    assert prompt.startswith("Context:\n[1] (")
    assert "retrieve" in result.timings_ms and "generate" in result.timings_ms


def test_empty_index_refuses_without_calling_the_model(services: Services, chat: FakeChat) -> None:
    result = services.answerer.ask("How many days of annual leave do I get?")
    assert result.refused and result.answer == REFUSAL and result.hits == []
    assert chat.calls == []


def test_weak_evidence_refuses_without_calling_the_model(indexed: Services, chat: FakeChat) -> None:
    strict = Answerer(indexed.retriever, chat, min_similarity=0.99)
    result = strict.ask("How many days of annual leave do I get?")
    assert result.refused and result.hits  # passages were found, but none was close enough
    assert chat.calls == []


def test_model_refusal_is_detected(indexed: Services, chat: FakeChat) -> None:
    chat.reply = "I cannot find this in the indexed documents."
    result = indexed.answerer.ask("How many days of jury duty leave do employees get?")
    assert result.refused and result.citations == []


# --- evaluation ---------------------------------------------------------------------------------


def test_hybrid_baseline_does_not_regress(indexed: Services) -> None:
    """Guards the offline hashing baseline; neural embeddings should do better (see README)."""
    summary = evaluate(load_golden(GOLDEN), indexed.retriever, k=4, min_similarity=0.05, mode="hybrid")
    assert summary.answerable == 24 and summary.unanswerable == 6
    assert summary.hit_at_k >= 0.9
    assert summary.mrr >= 0.75
    assert summary.suggested_min_similarity is not None


def test_evaluation_with_answers(indexed: Services, chat: FakeChat) -> None:
    items = [i for i in load_golden(GOLDEN) if i.id in {"q01", "u01"}]
    chat.reply = "Full-time employees accrue 25 days [1]."
    summary = evaluate(items, indexed.retriever, 4, 0.05, "hybrid", indexed.answerer)
    # q01 answered correctly; u01 answered instead of refused
    assert summary.answer_accuracy == 0.5


# --- REST API -----------------------------------------------------------------------------------


@pytest.fixture
def client(services: Services) -> Iterator[TestClient]:
    with TestClient(create_app(services)) as test_client:
        yield test_client


def test_api_flow(client: TestClient) -> None:
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["documents"] == 0 and health["embedding_backend"] == "hashing"

    report = client.post("/ingest").json()
    assert len(report["added"]) == 6
    assert len(client.get("/sources").json()) == 6

    hits = client.post("/search", json={"query": "parental leave primary caregiver", "k": 2}).json()
    assert len(hits) == 2 and hits[0]["source"] == "leave_policy.md"

    answer = client.post("/ask", json={"query": "How long is parental leave?"}).json()
    assert answer["refused"] is False and answer["citations"][0]["number"] == 1


@pytest.mark.parametrize(
    "body", [{"query": ""}, {"query": "x", "k": 0}, {"query": "x", "k": 21}, {"query": "x", "mode": "fuzzy"}]
)
def test_api_validates_requests(client: TestClient, body: dict[str, object]) -> None:
    assert client.post("/search", json=body).status_code == 422


def test_api_health_reports_database_outage(
    client: TestClient, services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down() -> dict[str, int]:
        raise OSError("connection refused")

    monkeypatch.setattr(services.store, "stats", down)
    body = client.get("/health").json()
    assert body["status"] == "degraded" and body["database"] is False


def test_api_reports_unavailable_model_as_503(client: TestClient, services: Services, chat: FakeChat) -> None:
    def unavailable(system: str, user: str) -> str:
        raise ModelUnavailableError("Chat model 'llama3.2' at http://localhost:11434 is unavailable")

    client.post("/ingest")
    chat.complete = unavailable  # type: ignore[method-assign]
    response = client.post("/ask", json={"query": "How many days of annual leave do I get?"})
    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"]


def test_api_ingest_reports_missing_folder(client: TestClient, services: Services, tmp_path: Path) -> None:
    services.settings.docs_dir = tmp_path / "missing"
    assert client.post("/ingest").status_code == 409


def test_openapi_schema_lists_all_routes(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert set(paths) == {"/health", "/sources", "/ingest", "/search", "/ask"}


# --- MCP ----------------------------------------------------------------------------------------


def test_mcp_tools(indexed: Services) -> None:
    server = build_mcp_server(indexed)

    async def run() -> None:
        tools = {t.name for t in await server.list_tools()}
        assert tools == {"search_knowledge", "ask", "list_sources"}

        found = await server.call_tool("search_knowledge", {"query": "How often are laptops refreshed?", "k": 2})
        passages = [json.loads(c.text) for c in found.content]  # type: ignore[union-attr]
        assert passages[0]["source"] == "it_support_guide.md"

        answered = await server.call_tool("ask", {"question": "How long is the probation period?"})
        payload = json.loads(answered.content[0].text)  # type: ignore[union-attr]
        assert payload["refused"] is False and payload["citations"]

    asyncio.run(run())
