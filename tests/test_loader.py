import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.loader import chunk_text, load_chunks


def test_chunk_overlap_and_coverage():
    words = [f"w{i}" for i in range(100)]
    text = " ".join(words)
    chunks = chunk_text(text, chunk_size=30, overlap=10)
    # step = 20, so starts at 0,20,40,60,80 -> 5 chunks
    assert len(chunks) == 5
    # consecutive chunks share `overlap` words
    first_tail = chunks[0].split()[-10:]
    second_head = chunks[1].split()[:10]
    assert first_tail == second_head
    # every word appears at least once
    seen = set()
    for c in chunks:
        seen.update(c.split())
    assert seen == set(words)


def test_chunk_validation():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_size=5, overlap=5)


def test_load_sample_docs():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    chunks = load_chunks(os.path.join(here, "docs"))
    assert len(chunks) > 0
    sources = {c.source for c in chunks}
    assert "faq.md" in sources
    # ids are unique
    assert len({c.id for c in chunks}) == len(chunks)
