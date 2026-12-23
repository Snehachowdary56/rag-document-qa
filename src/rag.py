"""RAG orchestration: ingest documents and answer questions over them."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from . import config, llm
from .embeddings import get_embedder
from .loader import load_chunks
from .vectorstore import FaissStore


@dataclass
class Answer:
    question: str
    answer: str
    sources: List[dict]  # retrieved chunk metadata, best first


class RAGPipeline:
    def __init__(self, embedder=None, store: FaissStore = None):
        self.embedder = embedder or get_embedder()
        self.store = store

    # --- indexing ---
    def ingest(self, docs_path: str) -> int:
        chunks = load_chunks(docs_path)
        if not chunks:
            raise ValueError(f"No supported documents found under {docs_path}")
        vectors = self.embedder.encode([c.text for c in chunks])
        self.store = FaissStore(dim=vectors.shape[1])
        self.store.add(vectors, [c.as_dict() for c in chunks])
        return len(chunks)

    def save(self, directory: str = config.INDEX_DIR) -> None:
        if self.store is None:
            raise RuntimeError("Nothing to save — ingest documents first.")
        self.store.save(directory)

    @classmethod
    def load(cls, directory: str = config.INDEX_DIR, embedder=None) -> "RAGPipeline":
        store = FaissStore.load(directory)
        return cls(embedder=embedder, store=store)

    # --- querying ---
    def retrieve(self, question: str, k: int = config.TOP_K) -> List[Tuple[float, dict]]:
        if self.store is None:
            raise RuntimeError("No index loaded — ingest or load first.")
        qv = self.embedder.encode([question])[0]
        return self.store.search(qv, k)

    def answer(self, question: str, k: int = config.TOP_K) -> Answer:
        contexts = self.retrieve(question, k)
        text = llm.generate_answer(question, contexts)
        return Answer(
            question=question,
            answer=text,
            sources=[meta for _, meta in contexts],
        )
