"""Central configuration for the RAG document-QA app.

Values can be overridden with environment variables so the same code runs
locally, in CI, or against a hosted LLM endpoint.
"""
import os

# --- Chunking ---
CHUNK_SIZE_WORDS = int(os.getenv("RAG_CHUNK_SIZE", "90"))
CHUNK_OVERLAP_WORDS = int(os.getenv("RAG_CHUNK_OVERLAP", "20"))

# --- Retrieval ---
TOP_K = int(os.getenv("RAG_TOP_K", "4"))

# --- Embeddings ---
# "auto" tries sentence-transformers and falls back to the offline hashing
# embedder if the model can't be loaded (e.g. no network). Force one with
# "sbert" or "hashing".
EMBEDDER = os.getenv("RAG_EMBEDDER", "auto")
SBERT_MODEL = os.getenv("RAG_SBERT_MODEL", "all-MiniLM-L6-v2")
HASHING_DIM = int(os.getenv("RAG_HASHING_DIM", "512"))

# --- LLM (OpenAI-compatible: OpenAI, Azure OpenAI, or a local server) ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
# Set OPENAI_BASE_URL to use Azure OpenAI or a local OpenAI-compatible server
# (e.g. Ollama at http://localhost:11434/v1).
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")

# --- Storage ---
INDEX_DIR = os.getenv("RAG_INDEX_DIR", "store")
