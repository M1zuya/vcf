from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag_service.seed import seed_if_empty
from rag_service.store import RagStore
from rag_service.orchestrator import DialogueOrchestrator


class DisabledEmbeddings:
    available = False
    error = "disabled for unit test"
    model_name = "disabled"


class RouteTests(unittest.TestCase):
    def test_modern_advice_and_emotional_turns_stay_social(self) -> None:
        queries = (
            "我被领导当众批评了，很难受，你怎么看？",
            "工作总做不好，我该怎么办？",
            "稳定和自由，我该选哪一个？",
            "你怎么看现在的职场？",
            "今天心情不太好，想和你聊聊。",
        )
        for query in queries:
            with self.subTest(query=query):
                self.assertEqual("social", DialogueOrchestrator.route_for(query))

    def test_character_facts_and_works_use_knowledge(self) -> None:
        queries = (
            "你的出生地确定是在碎叶城吗？",
            "人比黄花瘦出自哪里，写的是什么？",
            "乌台诗案之后你去了哪里？",
            "你和子由是什么关系？",
            "你的号是什么？",
            "请赏析《赤壁赋》。",
            "介绍一下你自己。",
        )
        for query in queries:
            with self.subTest(query=query):
                self.assertEqual("knowledge", DialogueOrchestrator.route_for(query))

    def test_memory_and_character_fact_can_be_combined(self) -> None:
        self.assertEqual(
            "memory",
            DialogueOrchestrator.route_for("记得我上次说的计划吗？"),
        )
        self.assertEqual(
            "knowledge_and_memory",
            DialogueOrchestrator.route_for("上次谈到《将进酒》，它出自哪里？"),
        )


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.store = RagStore(Path(self.temporary.name) / "rag.sqlite", embedding_backend=DisabledEmbeddings())
        seed_if_empty(self.store)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_exact_work_retrieval_for_each_character(self) -> None:
        cases = [
            ("su_shi", "大江东去", "sushi-v2-niannujiao"),
            ("li_bai", "天生我材必有用", "libai-v1-jiangjinjiu"),
            ("li_qingzhao", "寻寻觅觅", "liqz-v1-shengshengman"),
        ]
        for character_id, query, expected in cases:
            with self.subTest(character_id=character_id):
                results = self.store.search_knowledge(character_id, query, limit=3)
                self.assertTrue(results)
                self.assertEqual(expected, results[0]["chunk_id"])

    def test_knowledge_never_crosses_character_namespace(self) -> None:
        for character_id in ("su_shi", "li_bai", "li_qingzhao"):
            results = self.store.search_knowledge(character_id, "月亮 故乡 人生", limit=8)
            resolved = self.store.resolve_knowledge_character_id(character_id)
            self.assertTrue(all(item["character_id"] == resolved for item in results))

    def test_unknown_topic_abstains_without_semantic_backend(self) -> None:
        self.assertEqual([], self.store.search_knowledge("li_bai", "量子纠缠与芯片制程", limit=3))


if __name__ == "__main__":
    unittest.main()
