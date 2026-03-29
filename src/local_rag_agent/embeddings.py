from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from math import log1p, sqrt
import json
import logging
import re
import urllib.error
import urllib.request
from typing import Protocol, Sequence

from .config import Settings

logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class EmbeddingProvider(Protocol):
    model_name: str
    dimension: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...


def _normalize(vector: list[float]) -> list[float]:
    norm = sqrt(sum(value * value for value in vector))
    if not norm:
        return vector
    return [value / norm for value in vector]


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass(slots=True)
class HashingEmbeddingProvider:
    """Deterministic local embeddings for offline development."""

    dimension: int = 768
    model_name: str = "hashing-768"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        counts = Counter(_tokenize(text))
        for token, count in counts.items():
            digest = sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            weight = 1.0 + log1p(count)
            vector[index] += sign * weight
        return _normalize(vector)


@dataclass(slots=True)
class OllamaEmbeddingProvider:
    base_url: str
    model_name: str
    dimension: int = 768
    timeout_seconds: float = 30.0

    def ping(self) -> bool:
        self._request_json("GET", "/api/tags")
        return True

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        payload = {"model": self.model_name, "prompt": text}
        response = self._request_json("POST", "/api/embeddings", payload)
        embedding = response.get("embedding")
        if not isinstance(embedding, list):
            raise RuntimeError("Ollama embedding response did not include an embedding vector")
        return [float(value) for value in embedding]

    def _request_json(self, method: str, path: str, payload: dict | None = None) -> dict:
        url = f"{self.base_url.rstrip('/')}{path}"
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = response.read().decode("utf-8") or "{}"
                return json.loads(body)
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Failed to reach Ollama at {url}: {exc}") from exc


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.use_ollama:
        provider = OllamaEmbeddingProvider(
            base_url=settings.ollama_base_url,
            model_name=settings.ollama_embed_model,
            dimension=settings.embedding_dimension,
        )
        try:
            provider.ping()
            logger.info("Using Ollama embeddings with model %s", provider.model_name)
            return provider
        except Exception as exc:
            if not settings.allow_fallback:
                raise
            logger.warning("Falling back to hashing embeddings because Ollama is unavailable: %s", exc)
    return HashingEmbeddingProvider(dimension=settings.embedding_dimension)

