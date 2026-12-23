"""LLM answer generation over retrieved context.

Uses an OpenAI-compatible Chat Completions API (OpenAI, Azure OpenAI, or a
local server such as Ollama via OPENAI_BASE_URL). When no API key is set, it
falls back to an *extractive* answer that returns the most relevant retrieved
passage with its citation, so the app still runs and demos offline.
"""
from __future__ import annotations

from typing import List, Tuple

from . import config

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using ONLY the "
    "numbered context passages provided. Cite the passages you use with their "
    "number in square brackets, e.g. [1]. If the answer is not in the context, "
    "say you don't know."
)


def _build_user_prompt(question: str, contexts: List[Tuple[float, dict]]) -> str:
    lines = ["Context passages:"]
    for i, (_, meta) in enumerate(contexts, start=1):
        lines.append(f"[{i}] (source: {meta['source']}) {meta['text']}")
    lines.append("")
    lines.append(f"Question: {question}")
    lines.append("Answer (cite sources like [1]):")
    return "\n".join(lines)


def llm_available() -> bool:
    if not config.OPENAI_API_KEY:
        return False
    try:
        import openai  # noqa: F401
    except ImportError:
        return False
    return True


def _generate_openai(question: str, contexts: List[Tuple[float, dict]]) -> str:
    from openai import OpenAI

    kwargs = {"api_key": config.OPENAI_API_KEY}
    if config.OPENAI_BASE_URL:
        kwargs["base_url"] = config.OPENAI_BASE_URL
    client = OpenAI(**kwargs)
    resp = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(question, contexts)},
        ],
        temperature=0.0,
    )
    return resp.choices[0].message.content.strip()


def _generate_extractive(question: str, contexts: List[Tuple[float, dict]]) -> str:
    """Offline fallback: return the top passage(s) as the answer."""
    if not contexts:
        return "I don't know — no relevant context was found."
    top_text = contexts[0][1]["text"]
    note = (
        "[extractive fallback — no LLM key set; returning the most relevant "
        "passage verbatim]"
    )
    return f"{note}\n\n{top_text} [1]"


def generate_answer(question: str, contexts: List[Tuple[float, dict]]) -> str:
    if llm_available():
        return _generate_openai(question, contexts)
    return _generate_extractive(question, contexts)
