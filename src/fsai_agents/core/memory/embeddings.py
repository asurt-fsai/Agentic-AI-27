from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any, Protocol

_TOKEN_RE = re.compile(r"[a-z0-9_.\-]+", re.IGNORECASE)
HttpPostTransport = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]


class VectorEmbedder(Protocol):
    """Unified dense embedding protocol shared across Qdrant, SQLite, and HybridRetriever."""

    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


def _default_json_post(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} calling {url}: {body}") from exc


def calibrate_rerank_score(raw_score: float, *, is_logit: bool = False) -> float:
    """Normalize raw cross-encoder logits or scores cleanly into [0.0, 1.0]."""
    if is_logit or raw_score < 0.0 or raw_score > 1.0:
        clipped = max(-30.0, min(30.0, float(raw_score)))
        return 1.0 / (1.0 + math.exp(-clipped))
    return max(0.0, min(1.0, float(raw_score)))


class HashedNgramEmbedder:
    """Zero-dependency deterministic dense embedder for offline tests and CI."""

    def __init__(self, dims: int = 128) -> None:
        self.dims = dims

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        tokens = [tok.lower() for tok in _TOKEN_RE.findall(text)]
        features = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                for idx in range(len(tok) - 2):
                    features.append(tok[idx : idx + 3])
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dims
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            return [v / norm for v in vec]
        return vec

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]


class OllamaEmbedder:
    """Stdlib HTTP adapter for local Ollama embedding models (e.g. bge-m3)."""

    def __init__(
        self,
        *,
        model: str = "bge-m3",
        base_url: str | None = None,
        timeout: float = 30.0,
        transport: HttpPostTransport | None = None,
    ) -> None:
        raw_url = (
            base_url
            or os.environ.get("OLLAMA_URL")
            or os.environ.get("OLLAMA_BASE_URL")
            or "http://localhost:11434"
        )
        self.base_url = raw_url.rstrip("/").removesuffix("/v1")
        self.model = model
        self.timeout = timeout
        self._post = transport or _default_json_post

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._post(
            f"{self.base_url}/api/embed",
            {"model": self.model, "input": texts},
            {"Content-Type": "application/json"},
            self.timeout,
        )
        embeddings = resp.get("embeddings")
        if not isinstance(embeddings, list):
            raise RuntimeError(f"Unexpected Ollama /api/embed response: {resp}")
        return [[float(v) for v in vec] for vec in embeddings]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class OpenAICompatibleEmbedder:
    """Adapter for OpenAI-compatible embedding endpoints (Colab/vLLM/TEI/BGE-M3)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str = "BAAI/bge-m3",
        api_key: str = "",
        timeout: float = 30.0,
        transport: HttpPostTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._post = transport or _default_json_post

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = self._post(
            f"{self.base_url}/embeddings",
            {"model": self.model, "input": texts},
            headers,
            self.timeout,
        )
        rows = sorted(resp.get("data", []), key=lambda item: int(item.get("index", 0)))
        return [[float(v) for v in row["embedding"]] for row in rows]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HttpCrossEncoderClient:
    """Pluggable HTTP cross-encoder adapter for BAAI/bge-reranker-v2-m3 (Colab/TEI/Cohere)."""

    def __init__(
        self,
        *,
        endpoint_url: str,
        model: str = "BAAI/bge-reranker-v2-m3",
        api_key: str = "",
        timeout: float = 30.0,
        transport: HttpPostTransport | None = None,
    ) -> None:
        self.endpoint_url = endpoint_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._post = transport or _default_json_post

    def score_documents(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = self._post(
            self.endpoint_url,
            {"model": self.model, "query": query, "documents": documents},
            headers,
            self.timeout,
        )
        results = resp.get("results", [])
        scores = [0.0] * len(documents)
        for item in results:
            idx = int(item.get("index", -1))
            if 0 <= idx < len(scores):
                raw = float(item.get("relevance_score", item.get("score", 0.0)))
                scores[idx] = calibrate_rerank_score(raw)
        return scores
