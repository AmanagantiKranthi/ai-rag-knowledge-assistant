"""REST API: health, sources, ingest, search and ask."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import get_settings
from .providers import ModelUnavailableError
from .retrieval import RankedHit
from .services import Services, build_services


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(4, ge=1, le=20)
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"


class AskRequest(SearchRequest):
    pass


class HitOut(BaseModel):
    source: str
    page: int | None
    chunk_index: int
    content: str
    score: float
    similarity: float | None
    vector_rank: int | None
    keyword_rank: int | None
    retrievers: list[str]


class CitationOut(BaseModel):
    number: int
    source: str
    page: int | None
    chunk_index: int


class AskResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[CitationOut]
    hits: list[HitOut]
    timings_ms: dict[str, float]


class SourceOut(BaseModel):
    source: str
    sha256: str
    ingested_at: datetime
    chunks: int


class IngestResponse(BaseModel):
    added: list[str]
    updated: list[str]
    unchanged: list[str]
    removed: list[str]
    skipped_empty: list[str]
    chunks_written: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    database: bool
    documents: int | None
    chunks: int | None
    embedding_backend: str


def get_services(request: Request) -> Services:
    return request.app.state.services  # type: ignore[no-any-return]


Svc = Annotated[Services, Depends(get_services)]


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        svc = services or build_services(get_settings())
        svc.store.init_schema()
        app.state.services = svc
        yield

    app = FastAPI(
        title="RAG Knowledge Assistant",
        version=__version__,
        description="Grounded question answering over your documents with PostgreSQL + pgvector.",
        lifespan=lifespan,
    )

    @app.exception_handler(ModelUnavailableError)
    async def model_unavailable(request: Request, exc: ModelUnavailableError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/health", response_model=HealthResponse)
    def health(svc: Svc) -> HealthResponse:
        try:
            stats = svc.store.stats()
        except Exception:  # database down: report it rather than fail the probe
            return HealthResponse(
                status="degraded",
                version=__version__,
                database=False,
                documents=None,
                chunks=None,
                embedding_backend=svc.settings.embedding_backend,
            )
        return HealthResponse(
            status="ok",
            version=__version__,
            database=True,
            documents=stats["documents"],
            chunks=stats["chunks"],
            embedding_backend=svc.settings.embedding_backend,
        )

    @app.get("/sources", response_model=list[SourceOut])
    def sources(svc: Svc) -> list[SourceOut]:
        return [SourceOut(**row) for row in svc.store.list_sources()]

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(svc: Svc) -> IngestResponse:
        """Re-index the configured documents folder. Paths cannot be passed in, by design."""
        try:
            report = svc.ingest()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return IngestResponse.model_validate(report.as_dict())

    @app.post("/search", response_model=list[HitOut])
    def search(body: SearchRequest, svc: Svc) -> list[HitOut]:
        return [_hit_out(h) for h in svc.retriever.search(body.query, body.k, body.mode)]

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, svc: Svc) -> AskResponse:
        result = svc.answerer.ask(body.query, body.k, body.mode)
        return AskResponse(
            answer=result.answer,
            refused=result.refused,
            citations=[CitationOut(**c.__dict__) for c in result.citations],
            hits=[_hit_out(h) for h in result.hits],
            timings_ms=result.timings_ms,
        )

    return app


def _hit_out(hit: RankedHit) -> HitOut:
    return HitOut(
        source=hit.source,
        page=hit.page,
        chunk_index=hit.chunk_index,
        content=hit.content,
        score=hit.score,
        similarity=hit.similarity,
        vector_rank=hit.vector_rank,
        keyword_rank=hit.keyword_rank,
        retrievers=hit.retrievers,
    )
