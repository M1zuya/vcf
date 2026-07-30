from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .store import RagStore
from .generator import OpenAICompatibleGenerator


FACT_MARKERS = (
    "谁", "什么", "何时", "哪年", "哪里", "哪儿", "为何", "为什么", "从何", "由来",
    "怎样", "怎么", "如何", "关系", "号", "作品", "诗", "词", "赋", "经历", "黄州", "赤壁",
)
MEMORY_MARKERS = ("上次", "之前", "记得", "我喜欢", "我的", "偏好", "继续", "刚才")
KNOWLEDGE_ENTITY_MARKERS = ("苏轼", "东坡", "子瞻", "李白", "李清照", "《", "〉", "先生")
SOCIAL_MARKERS = ("你好", "在吗", "谢谢", "哈哈", "晚安", "再见")


@dataclass
class RetrievalResult:
    route: str
    knowledge: list[dict[str, Any]]
    memories: list[dict[str, Any]]
    latency_ms: dict[str, float]


class DialogueOrchestrator:
    def __init__(self, store: RagStore) -> None:
        self.store = store
        self.generator = OpenAICompatibleGenerator()

    @staticmethod
    def route_for(query: str, mode: str = "auto") -> str:
        if mode in {"knowledge", "memory", "knowledge_and_memory", "social"}:
            return mode
        cleaned = query.strip()
        knowledge = (
            any(marker in cleaned for marker in FACT_MARKERS)
            or any(marker in cleaned for marker in KNOWLEDGE_ENTITY_MARKERS)
            or (len(cleaned) >= 8 and any(mark in cleaned for mark in ("？", "?")))
        )
        memory = any(marker in query for marker in MEMORY_MARKERS)
        if knowledge and memory:
            return "knowledge_and_memory"
        if knowledge:
            return "knowledge"
        if memory:
            return "memory"
        return "social" if any(marker in cleaned for marker in SOCIAL_MARKERS) or len(cleaned) < 8 else "knowledge"

    def retrieve(self, request: dict[str, Any]) -> RetrievalResult:
        started = time.perf_counter_ns()
        route = self.route_for(request["query"], request.get("mode", "auto"))
        knowledge: list[dict[str, Any]] = []
        memories: list[dict[str, Any]] = []
        knowledge_ms = memory_ms = 0.0
        if route in {"knowledge", "knowledge_and_memory"}:
            stamp = time.perf_counter_ns()
            knowledge = self.store.search_knowledge(request["character_id"], request["query"], request.get("max_knowledge_chunks", 6))
            knowledge_ms = (time.perf_counter_ns() - stamp) / 1_000_000
        if route in {"memory", "knowledge_and_memory"}:
            stamp = time.perf_counter_ns()
            memories = self.store.search_memories(
                request["tenant_id"], request["character_id"], request["user_id"], request["query"], request.get("max_memory_items", 3)
            )
            memory_ms = (time.perf_counter_ns() - stamp) / 1_000_000
        total = (time.perf_counter_ns() - started) / 1_000_000
        return RetrievalResult(
            route=route,
            knowledge=knowledge,
            memories=memories,
            latency_ms={"knowledge": round(knowledge_ms, 3), "memory": round(memory_ms, 3), "total": round(total, 3)},
        )

    def build_prompt(self, request: dict[str, Any], result: RetrievalResult) -> str:
        character = self.store.get_character(request["character_id"])
        if not character:
            raise ValueError("unknown character_id")
        style_rules = "\n".join(f"- {rule}" for rule in character.get("style_rules", []))
        recent_turns = self.store.get_session_turns(
            request["tenant_id"], request["character_id"], request["user_id"], request["session_id"]
        )
        conversation = "\n".join(f"{turn['role']}: {turn['content']}" for turn in recent_turns[-6:]) or "- 无"
        memories = "\n".join(f"- {item['summary']}" for item in result.memories) or "- 无可用长期记忆"
        evidence = "\n\n".join(
            f"[{item['chunk_id']}｜{item['evidence_level']}级｜{item['source_locator']}]\n{item['text']}"
            for item in result.knowledge
        ) or "- 无检索到的史实资料"
        return (
            "[角色规则]\n"
            f"你是{character['display_name']}的数字角色。\n{style_rules}\n\n"
            "[近期会话]\n"
            f"{conversation}\n\n"
            "[可用用户记忆]\n"
            f"{memories}\n\n"
            "[可用史料]\n"
            f"{evidence}\n\n"
            "[回答要求]\n"
            "只能将可用史料作为历史事实依据；资料不足时明确说明。"
            "不要声称其他用户的经历，不要把后人解释说成角色亲历。\n\n"
            f"[用户问题]\n{request['query']}"
        )

    def fallback_answer(self, request: dict[str, Any], result: RetrievalResult) -> str:
        """Deterministic safe response until a production LLM provider is attached."""
        character = self.store.get_character(request["character_id"])
        name = character["display_name"] if character else request["character_id"]
        if result.knowledge:
            sources = "；".join(item["title"] for item in result.knowledge[:2])
            excerpt = result.knowledge[0]["text"]
            # Seed chunks contain an evidence statement followed by retrieval
            # guidance. Remove only the guidance, never cut through a quotation.
            for marker in ("回答时", "回答“", "讲解时", "解释时"):
                if marker in excerpt:
                    excerpt = excerpt.split(marker, 1)[0].rstrip("。；， ")
                    break
            return f"关于这个问题，我先依据已入库资料回答：{excerpt}。可参考：{sources}。"
        if result.route in {"knowledge", "knowledge_and_memory"}:
            return f"关于这个问题，目前{ name }的已审核资料库没有足够依据，我不想把推测当作史实。"
        if result.memories:
            return f"我记得你此前提到：{result.memories[0]['summary']}。你想从这个方向继续吗？"
        return f"我是{name}的数字角色。若你想讨论作品、经历或此前保存的偏好，我会先核对资料再回答。"

    @staticmethod
    def suggest_memory(query: str) -> dict[str, Any] | None:
        """Create a *candidate*, never a saved memory, from explicit preference cues."""
        markers = ("请记住", "记住", "我喜欢", "我希望", "以后请", "我偏好")
        if not any(marker in query for marker in markers):
            return None
        summary = query.strip()
        if len(summary) < 6 or len(summary) > 180:
            return None
        return {
            "memory_type": "preference",
            "summary": summary,
            "entities": [],
            "requires_consent": True,
        }

    def record_turn(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Persist a live turn and create at most one consent-gated candidate."""
        self.store.update_session(
            request["tenant_id"], request["character_id"], request["user_id"], request["session_id"],
            request["user_text"], request["assistant_text"],
        )
        candidate = self.suggest_memory(request["user_text"])
        if not candidate:
            return None
        memory_id = self.store.create_memory_candidate({
            "tenant_id": request["tenant_id"],
            "character_id": request["character_id"],
            "user_id": request["user_id"],
            "memory_type": candidate["memory_type"],
            "summary": candidate["summary"],
            "entities": candidate["entities"],
            "importance": 0.7,
            "consent": False,
            "source_turn_ids": [request["session_id"]],
        })
        return {**candidate, "memory_id": memory_id, "status": "pending"}

    def chat(self, request: dict[str, Any]) -> dict[str, Any]:
        result = self.retrieve(request)
        prompt = self.build_prompt(request, result)
        generated = self.generator.generate(prompt)
        answer = generated.text if generated else self.fallback_answer(request, result)
        memory_candidate = self.record_turn({
            **request,
            "user_text": request["query"],
            "assistant_text": answer,
        })
        return {
            "route": result.route,
            "answer": answer,
            "prompt_preview": prompt,
            "knowledge": result.knowledge,
            "memories": result.memories,
            "latency_ms": result.latency_ms,
            "generator": generated.provider if generated else "deterministic_fallback",
            "memory_candidate": memory_candidate,
        }
