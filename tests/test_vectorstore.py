import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.embeddings import HashingEmbedder
from src.vectorstore import FaissStore


def test_add_and_search_nearest():
    emb = HashingEmbedder(dim=256)
    texts = [
        "refund policy for annual plans",
        "data is encrypted with AES-256",
        "dashboards can be shared with a private link",
    ]
    vecs = emb.encode(texts)
    store = FaissStore(dim=vecs.shape[1])
    store.add(vecs, [{"source": "faq.md", "chunk_index": i, "text": t}
                     for i, t in enumerate(texts)])

    # The offline hashing embedder is lexical, so the query shares tokens with
    # the target passage (semantic matching is what sentence-transformers adds).
    q = emb.encode(["refund policy for annual plans"])[0]
    results = store.search(q, k=3)
    assert len(results) == 3
    # the refund passage should rank first
    assert "refund" in results[0][1]["text"]
    # scores are sorted descending
    scores = [s for s, _ in results]
    assert scores == sorted(scores, reverse=True)


def test_save_and_load(tmp_path):
    emb = HashingEmbedder(dim=128)
    vecs = emb.encode(["alpha", "beta"])
    store = FaissStore(dim=vecs.shape[1])
    store.add(vecs, [{"source": "a", "chunk_index": 0, "text": "alpha"},
                     {"source": "b", "chunk_index": 0, "text": "beta"}])
    store.save(str(tmp_path))

    loaded = FaissStore.load(str(tmp_path))
    assert loaded.index.ntotal == 2
    assert loaded.metadata[0]["text"] == "alpha"
