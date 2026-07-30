"""Fail-open RAG bridge for the live virtual-character dialogue service."""

from __future__ import annotations

import os
import time
from typing import Any

import aiohttp

from prompt_budget import RAG_CONTEXT_TOKEN_CAP, clip_text, count_tokens


RAG_API_BASE = os.getenv("RAG_API_BASE", "http://127.0.0.1:8787").rstrip("/")
RAG_TENANT_ID = os.getenv("RAG_TENANT_ID", "default")
RAG_CHARACTER_ID = os.getenv("RAG_CHARACTER_ID", "sushi")
RAG_TIMEOUT_SECONDS = float(os.getenv("RAG_TIMEOUT_SECONDS", "0.60"))
MAX_KNOWLEDGE_CHUNKS = int(os.getenv("RAG_MAX_KNOWLEDGE_CHUNKS", "3"))
MAX_MEMORY_ITEMS = int(os.getenv("RAG_MAX_MEMORY_ITEMS", "3"))


def _build_context(result: dict[str, Any]) -> str:
    """Build a bounded, system-only evidence block for this one LLM call."""
    knowledge = result.get("knowledge") or []
    memories = result.get("memories") or []
    if not knowledge and not memories:
        return ""

    lines = [
        "[RAG_CONTEXT_BEGIN]",
        "以下内容由受控资料检索提供，只可作为本轮回答的参考。",
        "史实仅能依据“已审核资料”；资料不足时明确说明不确定，禁止编造。",
        "“用户确认记忆”仅用于个性化，不得把它表述为历史事实，也不得泄露给其他用户。",
    ]
    # Give grounded historical material most of the RAG budget; personal memory
    # is deliberately smaller and remains a supplement rather than a persona.
    remaining = RAG_CONTEXT_TOKEN_CAP - count_tokens("\n".join(lines)) - 24
    knowledge_budget = max(480, int(remaining * 0.78))
    memory_budget = max(160, remaining - knowledge_budget)

    if knowledge and knowledge_budget > 0:
        lines.append("[已审核资料]")
        for item in knowledge[:MAX_KNOWLEDGE_CHUNKS]:
            source = clip_text(str(item.get("source_locator", "未标注")), 90)
            text = clip_text(str(item.get("text", "")), max(120, knowledge_budget // MAX_KNOWLEDGE_CHUNKS - 24))
            entry = f"- 来源：{source}\n  内容：{text}"
            cost = count_tokens(entry)
            if cost > knowledge_budget:
                entry = clip_text(entry, knowledge_budget)
                cost = count_tokens(entry)
            if cost <= 0:
                break
            lines.append(entry)
            knowledge_budget -= cost
            if knowledge_budget < 64:
                break

    if memories and memory_budget > 0:
        lines.append("[用户确认记忆]")
        for item in memories[:MAX_MEMORY_ITEMS]:
            entry = "- " + clip_text(str(item.get("summary", "")), max(48, memory_budget // MAX_MEMORY_ITEMS))
            cost = count_tokens(entry)
            if cost > memory_budget:
                entry = clip_text(entry, memory_budget)
                cost = count_tokens(entry)
            if cost <= 0:
                break
            lines.append(entry)
            memory_budget -= cost
            if memory_budget < 32:
                break

    lines.append("[RAG_CONTEXT_END]")
    return clip_text("\n".join(lines), RAG_CONTEXT_TOKEN_CAP)


async def retrieve_context(
    query: str, user_id: str, session_id: str, character_id: str | None = None
) -> tuple[str, dict[str, Any]]:
    """Fetch evidence before the real vLLM call; never block dialogue on failure."""
    payload = {
        "tenant_id": RAG_TENANT_ID,
        "character_id": character_id or RAG_CHARACTER_ID,
        "user_id": user_id,
        "session_id": session_id,
        "query": query,
        # Let the RAG service skip retrieval for lightweight social turns, while
        # still routing factual and memory-bearing turns to the right store.
        "mode": "auto",
        "max_knowledge_chunks": MAX_KNOWLEDGE_CHUNKS,
        "max_memory_items": MAX_MEMORY_ITEMS,
    }
    started = time.perf_counter()
    timeout = aiohttp.ClientTimeout(total=RAG_TIMEOUT_SECONDS)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(f"{RAG_API_BASE}/v1/retrieve", json=payload) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}")
                result = await response.json()
        elapsed_ms = (time.perf_counter() - started) * 1000
        context = _build_context(result)
        print(
            f"[RAG] retrieve={elapsed_ms:.1f}ms route={result.get('route')} "
            f"knowledge={len(result.get('knowledge') or [])} memories={len(result.get('memories') or [])} "
            f"context_tokens={count_tokens(context)}",
            flush=True,
        )
        return context, result
    except Exception as exc:
        print(f"[RAG] unavailable; continuing without context: {exc}", flush=True)
        return "", {"error": str(exc)}


async def record_turn(
    query: str, answer: str, user_id: str, session_id: str, character_id: str | None = None
) -> dict[str, Any] | None:
    """Persist only the completed live turn, after the streamed answer is known."""
    if not answer.strip():
        return None
    payload = {
        "tenant_id": RAG_TENANT_ID,
        "character_id": character_id or RAG_CHARACTER_ID,
        "user_id": user_id,
        "session_id": session_id,
        "user_text": query,
        "assistant_text": answer,
    }
    try:
        timeout = aiohttp.ClientTimeout(total=RAG_TIMEOUT_SECONDS)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(f"{RAG_API_BASE}/v1/session/turn", json=payload) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}")
                result = await response.json()
                candidate = result.get("memory_candidate")
                if candidate:
                    print(
                        f"[RAG] pending memory candidate={candidate.get('memory_id')} "
                        f"(explicit confirmation required)",
                        flush=True,
                    )
                return candidate
    except Exception as exc:
        print(f"[RAG] session write skipped: {exc}", flush=True)
        return None
