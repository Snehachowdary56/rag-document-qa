"""FAISS-backed vector store.

Stores L2-normalized vectors in a FAISS inner-product index (so search ranks
by cosine similarity) alongside the chunk metadata. Persists to disk as an
index file plus a JSON sidecar.
"""
from __future__ import annotations

import json
import os
from typing import List, Tuple

import faiss
import numpy as np


class FaissStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)  # inner product == cosine on unit vectors
        self.metadata: List[dict] = []

    def add(self, vectors: np.ndarray, metadatas: List[dict]) -> None:
        vectors = np.asarray(vectors, dtype="float32")
        if vectors.shape[0] != len(metadatas):
            raise ValueError("vectors and metadatas must have the same length")
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        self.index.add(vectors)
        self.metadata.extend(metadatas)

    def search(self, query_vec: np.ndarray, k: int) -> List[Tuple[float, dict]]:
        query_vec = np.asarray(query_vec, dtype="float32").reshape(1, -1)
        k = min(k, self.index.ntotal)
        if k == 0:
            return []
        scores, idxs = self.index.search(query_vec, k)
        results: List[Tuple[float, dict]] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            results.append((float(score), self.metadata[idx]))
        return results

    # --- persistence ---
    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        faiss.write_index(self.index, os.path.join(directory, "index.faiss"))
        with open(os.path.join(directory, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"dim": self.dim, "metadata": self.metadata}, f, ensure_ascii=False)

    @classmethod
    def load(cls, directory: str) -> "FaissStore":
        with open(os.path.join(directory, "meta.json"), "r", encoding="utf-8") as f:
            payload = json.load(f)
        store = cls(dim=payload["dim"])
        store.index = faiss.read_index(os.path.join(directory, "index.faiss"))
        store.metadata = payload["metadata"]
        return store
