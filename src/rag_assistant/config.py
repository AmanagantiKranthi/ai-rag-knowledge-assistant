"""Settings from environment variables (prefix RAG_) or a local .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5432/rag"
    docs_dir: Path = Path("documents")

    # Embeddings: "ollama" for real semantic search; "hashing" is a deterministic offline baseline
    embedding_backend: Literal["ollama", "hashing"] = "ollama"
    embed_model: str = "nomic-embed-text"
    embed_dim: int = Field(768, ge=8, le=4096)
    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "llama3.2"

    chunk_size: int = Field(900, ge=100)
    chunk_overlap: int = Field(150, ge=0)
    top_k: int = Field(4, ge=1, le=20)
    candidate_k: int = Field(20, ge=1, le=100)  # per retriever, before rank fusion
    rrf_k: int = Field(60, ge=1)  # reciprocal rank fusion constant
    # Refuse without calling the LLM when no chunk is at least this similar to the question
    min_similarity: float = Field(0.35, ge=-1.0, le=1.0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
