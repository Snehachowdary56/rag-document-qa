"""Document loading and chunking.

Reads .txt / .md (and .pdf when `pypdf` is installed) from a file or a
directory, then splits each document into overlapping word-based chunks.
Overlap keeps sentences that straddle a chunk boundary retrievable.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from typing import List

from . import config

TEXT_EXTS = {".txt", ".md", ".markdown"}


@dataclass
class Chunk:
    id: str
    source: str       # file the chunk came from
    chunk_index: int  # position of this chunk within its source
    text: str

    def as_dict(self) -> dict:
        return asdict(self)


def _read_file(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in TEXT_EXTS:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Reading PDFs needs 'pypdf' (pip install pypdf)."
            ) from e
        reader = PdfReader(path)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    raise ValueError(f"Unsupported file type: {path}")


def _iter_files(path: str) -> List[str]:
    if os.path.isfile(path):
        return [path]
    files: List[str] = []
    for root, _, names in os.walk(path):
        for name in sorted(names):
            ext = os.path.splitext(name)[1].lower()
            if ext in TEXT_EXTS or ext == ".pdf":
                files.append(os.path.join(root, name))
    return sorted(files)


def chunk_text(
    text: str,
    chunk_size: int = config.CHUNK_SIZE_WORDS,
    overlap: int = config.CHUNK_OVERLAP_WORDS,
) -> List[str]:
    """Split text into overlapping chunks of ~chunk_size words."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    words = text.split()
    if not words:
        return []
    step = chunk_size - overlap
    chunks: List[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if window:
            chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


def load_chunks(path: str) -> List[Chunk]:
    """Load every supported document under `path` and return its chunks."""
    chunks: List[Chunk] = []
    for file_path in _iter_files(path):
        text = _read_file(file_path)
        source = os.path.basename(file_path)
        for i, piece in enumerate(chunk_text(text)):
            chunks.append(
                Chunk(id=f"{source}#{i}", source=source, chunk_index=i, text=piece)
            )
    return chunks
