from __future__ import annotations

import math
import os
import json
import ssl
import subprocess
from typing import List, Optional


class Embedder:
    """Lightweight embedding client for bge-m3 via OpenAI-compatible API.

    Uses curl as the HTTP backend to work around Python urllib SSL issues
    with certain TLS 1.2 endpoints.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.base_url = (base_url or os.getenv("UMI_TIDE_EMBED_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.getenv("UMI_TIDE_EMBED_API_KEY", "")
        self.model = model or os.getenv("UMI_TIDE_EMBED_MODEL", "bge-m3")
        self._cache: dict[str, list[float]] = {}

    def embed(self, text: str) -> list[float]:
        if text in self._cache:
            return self._cache[text]
        vector = self._request([text])[0]
        self._cache[text] = vector
        return vector

    def embed_batch(self, texts: List[str]) -> List[list[float]]:
        missing = [t for t in texts if t not in self._cache]
        if missing:
            vectors = self._request(missing)
            for t, v in zip(missing, vectors):
                self._cache[t] = v
        return [self._cache[t] for t in texts]

    def _request(self, texts: List[str]) -> List[list[float]]:
        if not self.base_url or not self.api_key:
            raise RuntimeError(
                "Embedder requires base_url and api_key. "
                "Set them via constructor or env vars UMI_TIDE_EMBED_BASE_URL / UMI_TIDE_EMBED_API_KEY."
            )
        url = f"{self.base_url}/embeddings"
        payload = json.dumps({"input": texts, "model": self.model})
        cmd = [
            "curl", "-s", "-k", "-X", "POST", url,
            "-H", "Content-Type: application/json",
            "-H", f"Authorization: Bearer {self.api_key}",
            "-d", payload,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            raise RuntimeError(f"Embedding API curl error: {result.stderr}")
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Embedding API invalid JSON: {result.stdout[:200]}") from exc
        if "data" not in data:
            raise RuntimeError(f"Embedding API unexpected response: {result.stdout[:200]}")
        items = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in items]


def cosine_similarity_vectors(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
