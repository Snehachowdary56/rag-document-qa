# RAG Document QA — Chat With Your Documents

A retrieval-augmented generation (RAG) application in Python. It indexes a set
of documents, retrieves the passages most relevant to a question from a vector
store, and asks an LLM to answer **using only those passages, with citations**.

Built to demonstrate a practical GenAI pipeline: document ingestion, **chunking**,
**embeddings**, a **FAISS vector database**, semantic **retrieval**, prompt
construction, and **LLM** answer generation.

## How it works

```
documents (.md/.txt/.pdf)
        │  chunk into overlapping passages
        ▼
   embeddings  ──►  FAISS vector index  (cosine similarity)
        │
 question ──► embed ──► retrieve top-k passages
        │
        ▼
  prompt (question + numbered passages)  ──►  LLM  ──►  answer with [citations]
```

1. **Ingest** — documents are split into overlapping word chunks.
2. **Embed** — each chunk becomes a vector (sentence-transformers by default).
3. **Store** — vectors go into a FAISS inner-product index (cosine on unit vectors).
4. **Retrieve** — a question is embedded and the top-k nearest chunks are pulled.
5. **Generate** — the question and retrieved passages are sent to an LLM, which
   answers using only that context and cites the passages it used.

## Features
- Pluggable embeddings: **sentence-transformers** (semantic, default) with an
  automatic **offline hashing fallback** so it runs with no model download.
- **FAISS** vector store with save/load.
- LLM answers via any **OpenAI-compatible** endpoint (OpenAI, Azure OpenAI, or a
  local server such as Ollama); **extractive fallback** when no API key is set.
- Source citations on every answer.
- `.md`, `.txt`, and `.pdf` ingestion.
- Tested with `pytest`.

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env    # optional: add an LLM API key for generated answers
```

## Usage
```bash
# 1) Build the index from the sample docs (or point at your own folder)
python ingest.py docs/

# 2) Ask questions
python chat.py "What is the refund policy for annual plans?"
python chat.py                      # interactive mode
```

Example:
```
> How do I get support on the Team plan?
Answer: Team users get email support with a typical response within two
business days. [1]
Sources:
  [1] faq.md (chunk 1)
```

## Running modes
| | Embeddings | Answer generation |
|---|---|---|
| **Full** (recommended) | sentence-transformers (semantic) | LLM via OpenAI-compatible API |
| **Offline fallback** | hashing (lexical, no download) | extractive (returns top passage) |

The offline fallback lets the app (and its tests) run anywhere with no network
or API key. Semantic retrieval quality comes from the sentence-transformers
embedder; the hashing fallback is lexical (keyword overlap) by design.

## Configuration
Set via environment variables or `.env` (see `.env.example`): `OPENAI_API_KEY`,
`OPENAI_MODEL`, `OPENAI_BASE_URL`, `RAG_EMBEDDER` (`auto`/`sbert`/`hashing`),
`RAG_TOP_K`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`.

## Project structure
```
src/
  config.py       # settings (env-overridable)
  loader.py       # load + chunk documents
  embeddings.py   # sentence-transformers + hashing fallback
  vectorstore.py  # FAISS index (save/load/search)
  llm.py          # OpenAI-compatible generation + extractive fallback
  rag.py          # ingest + retrieve + answer orchestration
ingest.py         # CLI: build the index
chat.py           # CLI: ask questions
docs/             # sample knowledge base (fictional "Nimbus Analytics")
tests/            # pytest suite
```

## Tests
```bash
pytest -q
```

## Notes
- The documents under `docs/` are a small **sample** knowledge base about a
  fictional product; swap in your own files and re-run `ingest.py`.
- No real or private data is included.

## Author
**Sneha Gunturu** — Portfolio: https://snehachowdary56.github.io · LinkedIn: https://www.linkedin.com/in/sneha-gunturu-a30117258
