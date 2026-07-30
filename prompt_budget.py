"""Context budgeting for the real-time character LLM route.

The model uses an 8K context window.  Retrieved evidence is deliberately
bounded so it leaves room for the newest conversation turns and a natural
reply instead of silently truncating either at the vLLM boundary.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any


MODEL_CONTEXT_TOKENS = int(os.getenv("LLM_CONTEXT_TOKENS", "8192"))
OUTPUT_TOKEN_CAP = int(os.getenv("LLM_OUTPUT_TOKEN_CAP", "900"))
SAFETY_TOKENS = int(os.getenv("LLM_CONTEXT_SAFETY_TOKENS", "256"))
RAG_CONTEXT_TOKEN_CAP = int(os.getenv("RAG_CONTEXT_TOKEN_CAP", "2400"))
USER_INPUT_TOKEN_CAP = int(os.getenv("USER_INPUT_TOKEN_CAP", "900"))


@lru_cache(maxsize=1)
def _tokenizer() -> Any | None:
    """Load the local Qwen tokenizer once; never fetch from the network."""
    try:
        from transformers import AutoTokenizer

        bundled = os.path.join(
            os.path.dirname(__file__),
            "models", "hf_cache", "hub", "models--Qwen--Qwen2.5-7B-Instruct",
            "snapshots", "a09a35458c702b33eeacc393d103063234e8bc28",
        )
        model = os.getenv("LLM_TOKENIZER", bundled)
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        print(f"[prompt_budget] local tokenizer ready: {model}", flush=True)
        return tokenizer
    except Exception as exc:
        print(f"[prompt_budget] tokenizer unavailable; using conservative estimate: {exc}", flush=True)
        return None


def count_tokens(text: str) -> int:
    text = text or ""
    tokenizer = _tokenizer()
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    # Conservative fallback for Chinese-heavy dialogue and system prompts.
    return max(1, (len(text) + 1) // 2)


def clip_text(text: str, token_limit: int) -> str:
    text = text or ""
    if token_limit <= 0:
        return ""
    if count_tokens(text) <= token_limit:
        return text
    tokenizer = _tokenizer()
    if tokenizer is not None:
        ids = tokenizer.encode(text, add_special_tokens=False)[:token_limit]
        return tokenizer.decode(ids, skip_special_tokens=True).rstrip() + "…"
    return text[: max(1, token_limit * 2 - 1)].rstrip() + "…"


def message_tokens(message: dict[str, str]) -> int:
    # Small per-message allowance covers the ChatML role/template framing.
    return count_tokens(message.get("content", "")) + 8


def fit_history(
    history: list[dict[str, str]],
    available_tokens: int,
) -> list[dict[str, str]]:
    """Keep complete newest turns only; never split an older message in half."""
    selected: list[dict[str, str]] = []
    used = 0
    for message in reversed(history):
        cost = message_tokens(message)
        if used + cost > available_tokens:
            break
        selected.append(message)
        used += cost
    return list(reversed(selected))


def response_token_limit(prompt_tokens: int) -> int:
    remaining = MODEL_CONTEXT_TOKENS - prompt_tokens - SAFETY_TOKENS
    return max(64, min(OUTPUT_TOKEN_CAP, remaining))
