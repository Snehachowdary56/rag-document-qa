#!/usr/bin/env python3
"""Build a vector index from a folder of documents.

Usage:
    python ingest.py docs/
    python ingest.py docs/ --out store --embedder auto
"""
import argparse

from src import config
from src.embeddings import get_embedder
from src.rag import RAGPipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest documents into a vector index.")
    ap.add_argument("docs", help="File or directory of .txt/.md/.pdf documents")
    ap.add_argument("--out", default=config.INDEX_DIR, help="Output index directory")
    ap.add_argument(
        "--embedder",
        default=config.EMBEDDER,
        choices=["auto", "sbert", "hashing"],
        help="Embedding backend",
    )
    args = ap.parse_args()

    pipeline = RAGPipeline(embedder=get_embedder(args.embedder))
    n = pipeline.ingest(args.docs)
    pipeline.save(args.out)
    print(f"Indexed {n} chunks from '{args.docs}' into '{args.out}' "
          f"using embedder '{pipeline.embedder.name}'.")


if __name__ == "__main__":
    main()
