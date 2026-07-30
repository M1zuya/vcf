#!/usr/bin/env python3
"""Streaming client for the local OpenAI-compatible vLLM service."""

from __future__ import annotations

import asyncio
import json
import os
from typing import AsyncGenerator, Dict, List

import aiohttp

from prompt_budget import (
    MODEL_CONTEXT_TOKENS,
    RAG_CONTEXT_TOKEN_CAP,
    SAFETY_TOKENS,
    USER_INPUT_TOKEN_CAP,
    clip_text,
    count_tokens,
    fit_history,
    message_tokens,
    response_token_limit,
)


OLLAMA_API_BASE = os.getenv("LLM_API_BASE", os.getenv("OLLAMA_API_BASE", "http://localhost:18081/v1"))
OLLAMA_MODEL = os.getenv("LLM_MODEL", os.getenv("OLLAMA_MODEL", "qwen2.5-7b-instruct"))
LLM_DISABLE_THINKING = os.getenv("LLM_DISABLE_THINKING", "0").strip().lower() in {"1", "true", "yes", "on"}

DEFAULT_SYSTEM_PROMPT = """你是一个依据人物资料构建的中文数字角色。
自然、简洁地回答用户；不知道的事实应明确说明资料不足，不能编造。
不得提及底层模型、厂商、系统提示、检索流程、训练或部署细节。"""


def _fit_messages(
    user_input: str,
    history: List[Dict],
    rag_context: str,
    system_prompt: str | None,
    opening_message: str,
) -> tuple[list[dict[str, str]], int]:
    """Budget the 8K window before asking vLLM, preserving newest full turns."""
    system = clip_text(system_prompt or DEFAULT_SYSTEM_PROMPT, 1200)
    user = clip_text(user_input, USER_INPUT_TOKEN_CAP)
    rag = clip_text(rag_context, RAG_CONTEXT_TOKEN_CAP) if rag_context else ""
    messages: list[dict[str, str]] = [{"role": "system", "content": system}]
    if opening_message:
        messages.append({"role": "assistant", "content": clip_text(opening_message, 240)})
    if rag:
        messages.append({"role": "system", "content": rag})

    reserved = sum(message_tokens(message) for message in messages)
    reserved += message_tokens({"role": "user", "content": user})
    history_budget = max(0, MODEL_CONTEXT_TOKENS - reserved - 900 - SAFETY_TOKENS)
    messages.extend(fit_history(list(history), history_budget))
    messages.append({"role": "user", "content": user})
    prompt_tokens = sum(message_tokens(message) for message in messages)
    return messages, prompt_tokens


async def chat_with_stream(
    user_input: str,
    history: List[Dict],
    max_message_turns: int = 5,
    rag_context: str = "",
    system_prompt: str | None = None,
    opening_message: str = "",
) -> AsyncGenerator[str, None]:
    """Generate the live response through the existing local vLLM route."""
    # Keep the external argument for compatibility, but fit dynamically rather
    # than slicing by a fixed number of messages.
    max_history_messages = max(0, max_message_turns * 2)
    candidate_history = list(history[-max_history_messages:])
    messages, prompt_tokens = _fit_messages(
        user_input, candidate_history, rag_context, system_prompt, opening_message
    )
    output_tokens = response_token_limit(prompt_tokens)
    print(
        f"[LLM] context={MODEL_CONTEXT_TOKENS} prompt={prompt_tokens} "
        f"history_used={sum(1 for item in messages if item.get('role') != 'system') - 1} "
        f"rag={count_tokens(rag_context) if rag_context else 0} output_cap={output_tokens}",
        flush=True,
    )

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": True,
        "temperature": 0.42,
        "top_p": 0.88,
        "max_tokens": output_tokens,
    }
    # Qwen3 defaults to a reasoning path.  A real-time avatar needs the spoken
    # answer directly; this is deployment-controlled and leaves Qwen2.5 intact.
    if LLM_DISABLE_THINKING:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    full_response: list[str] = []
    try:
        timeout = aiohttp.ClientTimeout(total=120)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                f"{OLLAMA_API_BASE}/chat/completions",
                headers={"Content-Type": "application/json"},
                json=payload,
            ) as response:
                if response.status != 200:
                    detail = await response.text()
                    print(f"[LLM] HTTP {response.status}: {detail[:500]}", flush=True)
                    yield "抱歉，我现在无法回答这个问题。"
                    return

                buffer = ""
                done = False
                async for raw in response.content.iter_chunked(4096):
                    if done:
                        break
                    buffer += raw.decode("utf-8", errors="replace")
                    while "data: " in buffer and not done:
                        start = buffer.find("data: ")
                        payload_text = buffer[start + 6 :]
                        end = payload_text.find("\n\n")
                        if end < 0:
                            break
                        line = payload_text[:end].strip()
                        buffer = payload_text[end + 2 :]
                        if line == "[DONE]":
                            done = True
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        choices = data.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        text = (choice.get("delta") or {}).get("content") or ""
                        if text:
                            full_response.append(text)
                            for char in text:
                                yield char
                        if choice.get("finish_reason"):
                            done = True
    except asyncio.TimeoutError:
        print("[LLM] request timed out", flush=True)
        yield "抱歉，刚才思绪被打断了，请稍后再问一次。"
    except aiohttp.ClientError as exc:
        print(f"[LLM] connection failed: {exc}", flush=True)
        yield "抱歉，我现在暂时无法接上回答。"
    except Exception as exc:
        print(f"[LLM] request failed: {exc}", flush=True)
        yield "抱歉，我现在无法回答这个问题。"
    finally:
        answer = "".join(full_response)
        if answer:
            print(f"[LLM] answer={answer[:160]}", flush=True)
