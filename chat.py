#!/usr/bin/env python3
"""Ask questions against an indexed document set.

Usage:
    python chat.py "What is the refund policy?"
    python chat.py            # interactive loop
"""
import argparse

from src import config, llm
from src.embeddings import get_embedder
from src.rag import RAGPipeline


def _print_answer(ans) -> None:
    print("\nAnswer:\n" + ans.answer)
    print("\nSources:")
    seen = []
    for meta in ans.sources:
        if meta["source"] not in seen:
            seen.append(meta["source"])
    for i, meta in enumerate(ans.sources, start=1):
        print(f"  [{i}] {meta['source']} (chunk {meta['chunk_index']})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Query an indexed document set.")
    ap.add_argument("question", nargs="?", help="Question to ask (omit for interactive)")
    ap.add_argument("--index", default=config.INDEX_DIR, help="Index directory")
    ap.add_argument("--k", type=int, default=config.TOP_K, help="Passages to retrieve")
    ap.add_argument(
        "--embedder",
        default=config.EMBEDDER,
        choices=["auto", "sbert", "hashing"],
        help="Must match the embedder used at ingest time",
    )
    args = ap.parse_args()

    pipeline = RAGPipeline.load(args.index, embedder=get_embedder(args.embedder))
    mode = "LLM (OpenAI-compatible)" if llm.llm_available() else "extractive fallback"
    print(f"Loaded index '{args.index}' | embedder: {pipeline.embedder.name} | mode: {mode}")

    if args.question:
        _print_answer(pipeline.answer(args.question, k=args.k))
        return

    print("Ask a question (blank line to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        _print_answer(pipeline.answer(q, k=args.k))


if __name__ == "__main__":
    main()
