import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.embeddings import HashingEmbedder
from src.rag import RAGPipeline


def _pipeline():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pipe = RAGPipeline(embedder=HashingEmbedder(dim=512))
    n = pipe.ingest(os.path.join(here, "docs"))
    assert n > 0
    return pipe


def test_end_to_end_retrieval_and_answer():
    pipe = _pipeline()
    ans = pipe.answer("What is the refund policy?", k=3)
    assert ans.sources, "expected at least one retrieved source"
    # the FAQ should be the top source for a refund question
    assert ans.sources[0]["source"] == "faq.md"
    # extractive fallback (no LLM key) should surface refund wording
    assert "refund" in ans.answer.lower()


def test_pricing_question_retrieves_pricing_doc():
    pipe = _pipeline()
    ans = pipe.answer("How much does the Team plan cost?", k=3)
    top_sources = {s["source"] for s in ans.sources}
    assert "pricing.md" in top_sources
