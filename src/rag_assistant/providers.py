"""Embedding and chat model providers behind small protocols, so every step can be tested offline."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable
from typing import Protocol, TypeVar

from .config import Settings

T = TypeVar("T")

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "my",
        "our",
        "your",
        "we",
        "you",
    }
)


class ModelUnavailableError(RuntimeError):
    """The embedding or chat model could not be reached or is not installed."""


def _call_ollama(what: str, model: str, base_url: str, call: Callable[[], T]) -> T:
    import httpx
    import ollama

    try:
        return call()
    except (ConnectionError, httpx.HTTPError, ollama.ResponseError) as exc:
        raise ModelUnavailableError(
            f"{what} model '{model}' at {base_url} is unavailable ({exc}). "
            f"Is Ollama running, and has the model been pulled (ollama pull {model})?"
        ) from exc


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class ChatModel(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class HashingEmbedder:
    """Feature hashing of word unigrams and bigrams, L2-normalised.

    No model download and fully deterministic: used for tests, CI and an offline retrieval baseline.
    It captures shared words, not meaning, so it is a floor for what neural embeddings should beat.
    """

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        words = [w for w in _TOKEN.findall(text.lower()) if w not in _STOPWORDS]
        features = words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
        vec = [0.0] * self.dim
        for feature in features:
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            vec[index] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class OllamaEmbedder:
    """Embeddings from a local Ollama server (default model: nomic-embed-text, 768 dimensions)."""

    def __init__(self, model: str, base_url: str, dim: int) -> None:
        from langchain_ollama import OllamaEmbeddings

        self.dim = dim
        self.model, self.base_url = model, base_url
        self._client = OllamaEmbeddings(model=model, base_url=base_url)

    def _check(self, vectors: list[list[float]]) -> list[list[float]]:
        for v in vectors:
            if len(v) != self.dim:
                raise ValueError(f"Embedding model returned {len(v)} dimensions; RAG_EMBED_DIM is {self.dim}")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = _call_ollama("Embedding", self.model, self.base_url, lambda: self._client.embed_documents(texts))
        return self._check(vectors)

    def embed_query(self, text: str) -> list[float]:
        vector = _call_ollama("Embedding", self.model, self.base_url, lambda: self._client.embed_query(text))
        return self._check([vector])[0]


class OllamaChat:
    """Chat completions from a local Ollama server at temperature 0."""

    def __init__(self, model: str, base_url: str) -> None:
        from langchain_ollama import ChatOllama

        self.model, self.base_url = model, base_url
        self._client = ChatOllama(model=model, base_url=base_url, temperature=0)

    def complete(self, system: str, user: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = [SystemMessage(content=system), HumanMessage(content=user)]
        reply = _call_ollama("Chat", self.model, self.base_url, lambda: self._client.invoke(messages))
        return str(reply.content).strip()


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_backend == "hashing":
        return HashingEmbedder(settings.embed_dim)
    return OllamaEmbedder(settings.embed_model, settings.ollama_base_url, settings.embed_dim)


def build_chat(settings: Settings) -> ChatModel:
    return OllamaChat(settings.chat_model, settings.ollama_base_url)
