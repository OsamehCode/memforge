"""Pluggable embedding providers for hybrid recall.

The default, :class:`HashingEmbedder`, is local and dependency-free: it
hashes word unigrams/bigrams and character n-grams into a fixed-size,
L2-normalized vector (the classic "hashing trick"). That makes recall
robust to typos, morphology, and word-order changes — "deploying the
database" still resembles "database deployment" — without any model
download or network call. It is **not** a semantic embedding model:
synonyms with no shared characters ("car" vs "automobile") will not match.

For true semantics, plug in your own provider — any callable that maps a
list of texts to a list of float vectors, e.g. a local sentence-transformers
model or an embeddings API you control::

    from memforge import MemoryStore, CallableEmbedder

    store = MemoryStore("memory.db", embedder=CallableEmbedder(my_embed_fn))

memforge itself never makes a network call; if your callable does, that is
your explicit choice.
"""

from __future__ import annotations

import hashlib
import math
from typing import Callable, Protocol, Sequence, runtime_checkable

from .text import features, normalize_text, tokenize


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Anything that turns texts into equal-length float vectors."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per input text, all the same length."""
        ...


class HashingEmbedder:
    """Deterministic local embedder: hashed word + character n-grams.

    Args:
        dim: Vector dimensionality (default 256). Larger dims reduce hash
            collisions at trivial cost for agent-scale stores.
    """

    name = "hashing"

    def __init__(self, dim: int = 256) -> None:
        if dim < 16:
            raise ValueError("dim must be at least 16")
        self.dim = int(dim)

    def _features(self, text: str) -> list[tuple[str, float]]:
        tokens = tokenize(text)
        feats: list[tuple[str, float]] = []
        for feat in features(tokens):
            feats.append((feat, 1.0 if "\x00" not in feat else 0.6))
        # Character 3-5 grams over the normalized text (spaces collapsed):
        # catches typos and morphological variants tokenization misses.
        squashed = " ".join(normalize_text(text).split())
        padded = f" {squashed} "
        for n in (3, 4, 5):
            weight = 0.35 if n < 5 else 0.25
            for i in range(len(padded) - n + 1):
                feats.append((f"#{padded[i:i + n]}", weight))
        return feats

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for feat, weight in self._features(text):
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vec[bucket] += sign * weight
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


class CallableEmbedder:
    """Adapt a user-supplied ``texts -> vectors`` callable to the protocol.

    Use this for a real semantic model (local or API) without memforge
    taking a dependency on it. The callable receives a list of strings and
    must return one equal-length sequence of floats per string.
    """

    name = "callable"

    def __init__(self, fn: Callable[[Sequence[str]], Sequence[Sequence[float]]]) -> None:
        if not callable(fn):
            raise TypeError("fn must be callable")
        self._fn = fn

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raw = self._fn(list(texts))
        vectors = [[float(x) for x in vec] for vec in raw]
        if len(vectors) != len(texts):
            raise ValueError(
                f"embedding callable returned {len(vectors)} vectors "
                f"for {len(texts)} texts"
            )
        if vectors and len({len(v) for v in vectors}) != 1:
            raise ValueError("embedding callable returned inconsistent dimensions")
        return vectors


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in [-1, 1]; 0.0 for zero/mismatched vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))
