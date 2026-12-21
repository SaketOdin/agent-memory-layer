"""Embedder adapters.

``HashingEmbedder`` is deterministic and dependency-free (feature hashing of stemmed terms plus
character trigrams). It is a *lexical* stand-in that keeps CI and the benchmark offline and
reproducible; it does not capture synonyms. ``FastEmbedEmbedder`` plugs in a real sentence
embedding model through the same port (optional ``embeddings`` extra; not exercised in CI).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any

from aml.text import terms


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class HashingEmbedder:
    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % self.dim
        sign = 1.0 if h[4] & 1 else -1.0
        return idx, sign

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for term in terms(text):
            idx, sign = self._bucket("w:" + term)
            vec[idx] += sign
            padded = f"#{term}#"
            for i in range(len(padded) - 2):
                idx, sign = self._bucket("c:" + padded[i : i + 3])
                vec[idx] += 0.3 * sign
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec


class FastEmbedEmbedder:  # pragma: no cover - optional dependency, not run in CI
    def __init__(self, model_name: str, dim: int) -> None:
        from fastembed import TextEmbedding

        self._model: Any = TextEmbedding(model_name)
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        return [float(x) for x in next(iter(self._model.embed([text])))]
