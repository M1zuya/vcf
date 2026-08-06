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
SESSION_SUMMARY_TOKEN_CAP = int(os.getenv("RAG_SESSION_SUMMARY_TOKEN_CAP", "900"))


def _build_context(result: dict[str, Any]) -> str:
    """Build a bounded, system-only evidence block for this one LLM call."""
    knowledge = result.get("knowledge") or []
    memories = result.get("memories") or []
    session_summary = str(result.get("session_summary") or "").strip()
    route = str(result.get("route") or "").strip()
    # Lightweight social turns should feel like a person replying, not like the
    # character is consulting notes. Continuity turns are routed as memory by
    # the RAG service, so they still receive summaries when needed.
    if route == "social" and not knowledge and not memories and not session_summary:
        return ""
    if not knowledge and not memories and not session_summary:
        return ""

    lines = [
        "[RAG_CONTEXT_BEGIN]",
        "这是本轮可选事实补丁，不是回答模板，也不是角色口吻来源。",
        "保持角色 persona 的判断方式和说话节奏；不要因为有资料就主动解释、总结或引用来源。",
        "只有用户询问史实、作品、出处、版本或上下文承接时，才使用下面资料。",
        "用户谈现代烦恼、一般观点或请求建议时，即使检索返回历史资料，也不要用人物生平作类比，不要编造“我年轻时也经历过”；只让人物自己的观察和判断方式自然体现。",
        "用户要求自我介绍时，只选择少量资料帮助呈现人物性情与志趣；不得逐条复述命中资料，也不得按生平时间线拼成完整传记。",
        "史实、作品解释、人物关系、时间地点只能依据“已审核资料”；资料不足时简短说明不确定。",
        "“本次连接短期摘要”只用于接上当前任务，不得当作历史事实，也不要复述摘要本身。",
        "“用户确认记忆”只用于理解用户偏好，不得表述为历史事实，也不得泄露给其他用户。",
    ]
    # Session summary is short-term memory: it survives a reconnect and stays
    # present after the in-process history rolls over. It is deliberately
    # separate from historical evidence and consented long-term memory.
    remaining = RAG_CONTEXT_TOKEN_CAP - count_tokens("\n".join(lines)) - 24
    if session_summary and remaining > 0:
        summary_budget = min(SESSION_SUMMARY_TOKEN_CAP, max(240, int(remaining * 0.36)))
        lines.append("[本次连接短期摘要]")
        compact_summary = clip_text(session_summary, summary_budget)
        lines.append(compact_summary)
        remaining -= count_tokens(compact_summary)

    # Give grounded historical material most of the remaining budget; personal
    # memory remains a supplement rather than a persona.
    knowledge_budget = memory_budget = 0
    if knowledge and memories:
        knowledge_budget = max(0, int(remaining * 0.78))
        memory_budget = max(0, remaining - knowledge_budget)
    elif knowledge:
        knowledge_budget = max(0, remaining)
    elif memories:
        memory_budget = max(0, remaining)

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
