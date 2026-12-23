"""Pluggable text embedders.

`get_embedder()` returns a sentence-transformers embedder when the model can
be loaded, and otherwise a dependency-free hashing embedder so the pipeline
still runs offline (and in CI). Both return L2-normalized float32 vectors, so
an inner-product search over them is cosine similarity.
"""
from __future__ import annotations

import hashlib
import re
from typing import List

import numpy as np

from . import config

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class HashingEmbedder:
    """Offline fallback: hashes tokens into a fixed-dim bag-of-words vector.

    Not semantic like a neural model, but deterministic, fast, and
    dependency-free, so retrieval works without any model download. Used for
    tests and when sentence-transformers cannot be loaded.
    """

    name = "hashing"

    def __init__(self, dim: int = config.HASHING_DIM):
        self.dim = dim

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype="float32")
        for tok in _TOKEN_RE.findall(text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        return vec

    def encode(self, texts: List[str]) -> np.ndarray:
        mat = np.vstack([self._embed_one(t) for t in texts])
        return _normalize(mat)


class SbertEmbedder:
    """Semantic embeddings via sentence-transformers (default, best quality)."""

    def __init__(self, model_name: str = config.SBERT_MODEL):
        from sentence_transformers import SentenceTransformer  # lazy import

        self.model = SentenceTransformer(model_name)
        self.name = f"sbert:{model_name}"

    def encode(self, texts: List[str]) -> np.ndarray:
        vecs = self.model.encode(texts, convert_to_numpy=True)
        return _normalize(vecs)


def get_embedder(prefer: str = None):
    """Return an embedder. prefer: 'auto' | 'sbert' | 'hashing'."""
    prefer = prefer or config.EMBEDDER
    if prefer == "hashing":
        return HashingEmbedder()
    if prefer in ("auto", "sbert"):
        try:
            return SbertEmbedder()
        except Exception as e:
            if prefer == "sbert":
                raise
            print(
                f"[embeddings] sentence-transformers unavailable ({type(e).__name__}); "
                "falling back to offline hashing embedder."
            )
            return HashingEmbedder()
    raise ValueError(f"Unknown embedder: {prefer}")
