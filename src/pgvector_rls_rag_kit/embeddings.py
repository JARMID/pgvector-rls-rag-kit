"""Deterministic local hash embedder and optional Azure OpenAI embedder."""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Mapping, Sequence
from typing import Protocol
from urllib.parse import urlparse

import httpx

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbeddingProvider(Protocol):
    """Protocol implemented by local and cloud embedding backends."""

    @property
    def provider_name(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def embed(self, text: str) -> list[float]: ...


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length numeric vectors."""

    if len(vec_a) != len(vec_b):
        raise ValueError("Vectors must have matching dimensions")
    if not vec_a:
        raise ValueError("Vectors cannot be empty")

    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


class DeterministicHashEmbedder:
    """Zero-dependency deterministic embedder for offline tests and CI runs."""

    def __init__(self, dimensions: int = 8) -> None:
        if dimensions < 2:
            raise ValueError("Embedding dimensions must be at least 2")
        self._dimensions = dimensions

    @property
    def provider_name(self) -> str:
        return "deterministic"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, text: str) -> list[float]:
        """Project normalized tokens and character 3-grams onto a unit vector."""

        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return [0.0] * self._dimensions

        features: list[str] = list(tokens)
        for token in tokens:
            if len(token) >= 3:
                for idx in range(len(token) - 2):
                    features.append(token[idx : idx + 3])

        buckets = [0.0] * self._dimensions
        for feature in features:
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            slot = int.from_bytes(digest[:4], "big") % self._dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 1.0 + (digest[5] / 255.0) * 0.25
            buckets[slot] += sign * weight

        norm = math.sqrt(sum(val * val for val in buckets))
        if norm == 0.0:
            return [0.0] * self._dimensions
        return [round(val / norm, 6) for val in buckets]


class AzureOpenAIEmbedder:
    """Azure OpenAI embeddings client for production pgvector deployments."""

    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str,
        deployment: str,
        api_version: str = "2024-06-01",
        dimensions: int = 1536,
        timeout_seconds: float = 15.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        parsed = urlparse(endpoint.strip())
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("AZURE_OPENAI_ENDPOINT must be a valid https URL")
        if not api_key.strip():
            raise ValueError("AZURE_OPENAI_API_KEY cannot be empty")
        if not deployment.strip():
            raise ValueError("AZURE_OPENAI_EMBEDDING_DEPLOYMENT cannot be empty")
        if dimensions < 2:
            raise ValueError("Embedding dimensions must be at least 2")

        self._endpoint = endpoint.rstrip("/")
        self._api_key = api_key.strip()
        self._deployment = deployment.strip()
        self._api_version = api_version.strip()
        self._dimensions = dimensions
        self._timeout = timeout_seconds
        self._client = http_client

    @property
    def provider_name(self) -> str:
        return "azure_openai"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, text: str) -> list[float]:
        """Request an embedding vector from the configured Azure OpenAI deployment."""

        url = (
            f"{self._endpoint}/openai/deployments/{self._deployment}/embeddings"
            f"?api-version={self._api_version}"
        )
        headers = {
            "api-key": self._api_key,
            "Content-Type": "application/json",
        }
        payload = {"input": text}

        if self._client is not None:
            response = self._client.post(url, headers=headers, json=payload)
        else:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(url, headers=headers, json=payload)

        response.raise_for_status()
        body = response.json()
        data = body.get("data")
        if not isinstance(data, list) or not data:
            raise ValueError("Azure OpenAI response did not include embedding data")

        vector = data[0].get("embedding")
        if not isinstance(vector, list) or len(vector) != self._dimensions:
            raise ValueError("Azure OpenAI returned unexpected embedding dimensions")

        normalized = [float(item) for item in vector]
        if not all(math.isfinite(item) for item in normalized):
            raise ValueError("Azure OpenAI returned non-finite embedding values")
        return normalized


def build_embedder_from_env(env: Mapping[str, str] | None = None) -> EmbeddingProvider:
    """Instantiate the configured embedding backend from environment variables."""

    source = os.environ if env is None else env
    provider = source.get("EMBEDDING_PROVIDER", "deterministic").strip().lower()
    raw_dims = source.get("EMBEDDING_DIMENSIONS", "").strip()

    if provider == "deterministic":
        dims = int(raw_dims) if raw_dims else 8
        return DeterministicHashEmbedder(dimensions=dims)

    if provider == "azure_openai":
        dims = int(raw_dims) if raw_dims else 1536
        return AzureOpenAIEmbedder(
            endpoint=source.get("AZURE_OPENAI_ENDPOINT", ""),
            api_key=source.get("AZURE_OPENAI_API_KEY", ""),
            deployment=source.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", ""),
            api_version=source.get("AZURE_OPENAI_API_VERSION", "2024-06-01"),
            dimensions=dims,
        )

    raise ValueError("Unsupported EMBEDDING_PROVIDER value")
