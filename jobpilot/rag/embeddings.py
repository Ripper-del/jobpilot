"""Embedding providers. `ollama` is the real one; `fake` is deterministic and offline,
used by tests and demos so the project runs without a model server."""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx

from ..config import Settings


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


_TOKEN = re.compile(r"[a-zа-яіїєґ0-9+#]+", re.IGNORECASE)
_STOP = frozenset(["a", "an", "and", "or", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from", "as", "is", "are", "be", "it", "its", "this", "that", "any", "all", "not", "no", "your", "our", "you", "we", "has", "have", "had", "using", "use", "used"])
_SUFFIXES = ("ments", "ment", "ing", "ers", "er", "ed", "es", "s")


def _stem(tok: str) -> str:
    for suf in _SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[: -len(suf)]
    return tok


class FakeEmbedder:
    """Signed hashing bag-of-words with stop words and light stemming. Texts that share
    meaningful words get similar vectors, which is enough to test retrieval logic
    deterministically and offline. It is NOT a semantic model."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in _TOKEN.findall(text.lower()):
            if tok in _STOP:
                continue
            h = int(hashlib.md5(_stem(tok).encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class OllamaEmbedder:
    def __init__(self, url: str, model: str, dim: int):
        self.url, self.model, self.dim = url.rstrip("/"), model, dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        with httpx.Client(timeout=120) as client:
            r = client.post(f"{self.url}/api/embed", json={"model": self.model, "input": texts})
            r.raise_for_status()
            vectors = r.json()["embeddings"]
        if vectors and len(vectors[0]) != self.dim:
            raise ValueError(f"model returned {len(vectors[0])} dims, EMBED_DIM is {self.dim}")
        return vectors


def get_embedder(settings: Settings) -> Embedder:
    if settings.embed_provider == "fake":
        return FakeEmbedder(settings.embed_dim)
    return OllamaEmbedder(settings.ollama_url, settings.embed_model, settings.embed_dim)
