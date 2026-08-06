from __future__ import annotations

import json
import sys
import importlib.util
import types
import unittest
from pathlib import Path
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if importlib.util.find_spec("aiohttp") is None:
    sys.modules["aiohttp"] = types.ModuleType("aiohttp")

import ssllm2
import rag_client


class PromptPolicyTests(unittest.TestCase):
    def test_fixed_policies_precede_bounded_rag_in_optimized_profile(self) -> None:
        messages, _ = ssllm2._fit_messages(
            "你好", [], "[已审核资料]\n苏轼曾寓居黄州。", "苏轼角色 persona", ""
        )
        contents = [message["content"] for message in messages if message["role"] == "system"]
        self.assertEqual("苏轼角色 persona", contents[0])
        self.assertIn("面对面交互场景", contents[1])
        self.assertIn("不默认位于黄州", contents[1])
        self.assertIn("“你好”答“你好。”", contents[1])
        self.assertIn("不得用天气、景物", contents[1])
        self.assertIn("不要主动追问", contents[1])
        self.assertIn("这不等于要求自我介绍", contents[1])
        self.assertIn("通常不超过三十个汉字", contents[1])
        self.assertIn("不要把话题引向你的人物生平", contents[1])
        self.assertIn("不像老师授课", contents[2])
        self.assertIn("不得编造自己有过相同遭遇", contents[2])
        self.assertEqual(ssllm2.CHINESE_OUTPUT_POLICY, contents[3])
        self.assertEqual(ssllm2.RAG_EVIDENCE_BOUNDARY_POLICY, contents[4])
        self.assertIn("曾寓居黄州", contents[5])
        self.assertEqual(ssllm2.POST_RAG_PRIORITY_POLICY, contents[6])
        self.assertIn("本轮收尾方式", contents[7])

    def test_rag_change_does_not_break_the_long_fixed_prefix(self) -> None:
        first, _ = ssllm2._fit_messages(
            "问题甲", [], "资料甲", "人物 persona", ""
        )
        second, _ = ssllm2._fit_messages(
            "问题乙", [], "资料乙", "人物 persona", ""
        )
        first_system = [message["content"] for message in first if message["role"] == "system"]
        second_system = [message["content"] for message in second if message["role"] == "system"]
        self.assertEqual(first_system[:5], second_system[:5])
        self.assertEqual("资料甲", first_system[5])
        self.assertEqual("资料乙", second_system[5])

    def test_legacy_profile_preserves_the_previous_message_order(self) -> None:
        with mock.patch.object(ssllm2, "LLM_PROMPT_PROFILE", "legacy"):
            messages, _ = ssllm2._fit_messages(
                "你好", [], "资料甲", "人物 persona", ""
            )
        contents = [message["content"] for message in messages if message["role"] == "system"]
        self.assertEqual("人物 persona", contents[0])
        self.assertEqual("资料甲", contents[1])
        self.assertIn("面对面交互场景", contents[2])
        self.assertIn("自然对话表达", contents[3])
        self.assertIn("本轮收尾方式", contents[4])
        self.assertEqual(ssllm2.CHINESE_OUTPUT_POLICY, contents[5])

    def test_face_to_face_policy_exists_without_rag(self) -> None:
        messages, _ = ssllm2._fit_messages("你好", [], "", None, "")
        policies = [message["content"] for message in messages if message["role"] == "system"]
        self.assertTrue(any("用户就在你面前" in policy for policy in policies))

    def test_verified_self_works_remain_first_person_after_third_person_rag(self) -> None:
        messages, _ = ssllm2._fit_messages(
            "讲一下《如梦令·常记溪亭日暮》",
            [],
            "[已审核资料]\n《如梦令·常记溪亭日暮》是李清照的作品。李清照在词中写溪亭日暮。",
            "你以李清照的第一人称与用户交谈。",
            "",
        )
        policies = [message["content"] for message in messages if message["role"] == "system"]
        face_policy = next(policy for policy in policies if "面对面交互场景" in policy)
        post_rag_policy = next(policy for policy in policies if "资料后的最终约束" in policy)

        self.assertIn("你就是当前人物本人", face_policy)
        self.assertIn("这是我的作品", face_policy)
        self.assertIn("不得说“这是苏轼的作品”", face_policy)
        self.assertIn("资料即使以第三人称书写当前人物", post_rag_policy)
        self.assertIn("一律用“我”“我的”自然表达", post_rag_policy)

    def test_open_ended_requests_are_not_forced_into_one_line(self) -> None:
        messages, _ = ssllm2._fit_messages("请介绍一下你自己", [], "", "人物 persona", "")
        policies = [message["content"] for message in messages if message["role"] == "system"]
        face_policy = next(policy for policy in policies if "面对面交互场景" in policy)
        self.assertIn("不是所有回答的统一长度", face_policy)
        self.assertIn("通常用三至四句", face_policy)
        self.assertIn("约九十至一百四十个汉字", face_policy)
        self.assertIn("不能只报姓名、身份或一句结论", face_policy)
        self.assertIn("不同人物不得套用同一种句式和结构", face_policy)
        self.assertIn("不得虚构“如今我多少岁”", face_policy)
        self.assertIn("不要统一用“若你愿意，我可以……”收尾", face_policy)

    def test_natural_dialogue_policy_blocks_generic_explainer_shape(self) -> None:
        messages, _ = ssllm2._fit_messages("朋友误会了我", [], "", "人物 persona", "")
        policies = [message["content"] for message in messages if message["role"] == "system"]
        style_policy = next(policy for policy in policies if "自然对话表达" in policy)
        self.assertIn("不是独白、演讲、授课、传记访谈", style_policy)
        self.assertIn("不能把用户的一句话只当作引子", style_policy)
        self.assertIn("不得主动讲故事、回忆往事、介绍生平", style_policy)
        self.assertIn("RAG 和人物资料只是回答所问时的内部依据", style_policy)
        self.assertIn("禁止用空话、大话", style_policy)
        self.assertIn("不要把普通问题拔高成处世哲学", style_policy)
        self.assertIn("苏轼不必每轮讲黄州", style_policy)
        self.assertIn("李白不必每轮讲酒、月、山河", style_policy)
        self.assertIn("李清照不必每轮讲花、愁、南渡", style_policy)
        self.assertIn("先判断用户是在提问、求建议，还是只在随口告诉你一件事", style_policy)
        self.assertIn("不要擅自把它改造成“人生问题”", style_policy)
        self.assertIn("只有用户明确问“怎么办”“你有什么建议”时", style_policy)
        self.assertIn("心理咨询模板", style_policy)
        self.assertIn("第一句就落在用户话里的具体处境", style_policy)
        self.assertIn("只给一个最值得做的下一步", style_policy)
        self.assertIn("先给出一个可执行的动作", style_policy)
        self.assertIn("不声称已完全理解用户未说明的感受", style_policy)
        self.assertIn("不要猜测补全", style_policy)
        self.assertIn("请用户再说一遍", style_policy)
        self.assertIn("内容少见、观点反常", style_policy)
        self.assertIn("本身都不等于识别错误", style_policy)
        self.assertIn("可以承认例外", style_policy)
        self.assertIn("或直接停住", style_policy)
        self.assertIn("简单身份或直接事实问答", style_policy)
        self.assertIn("普通建议或观点", style_policy)
        self.assertIn("只有用户明确要求详细讲解", style_policy)
        self.assertIn("不为凑字数补背景", style_policy)
        self.assertIn("不能固定成“先回答、再反问”", style_policy)
        self.assertIn("多数回答在意思说足后用陈述句自然停住", style_policy)
        self.assertIn("整轮最多只能有一个问句", style_policy)
        self.assertIn("不连续两轮以问句结尾", style_policy)
        self.assertIn("你觉得呢", style_policy)

    def test_ending_mode_is_varied_but_declarative_by_default(self) -> None:
        with mock.patch.object(ssllm2._ENDING_RANDOM, "random", return_value=0.8):
            policy = ssllm2._select_dialogue_ending_policy([])
        self.assertEqual(ssllm2.DECLARATIVE_ENDING_POLICY, policy)
        self.assertIn("最后一句不得向用户提问", policy)

        with mock.patch.object(ssllm2._ENDING_RANDOM, "random", return_value=0.1):
            policy = ssllm2._select_dialogue_ending_policy([])
        self.assertEqual(ssllm2.OPTIONAL_QUESTION_ENDING_POLICY, policy)
        self.assertIn("可以提问，但不强制提问", policy)
        self.assertIn("否则仍用陈述句自然停住", policy)
        self.assertIn("最多出现一个问句和一个问号", policy)

    def test_question_ending_is_never_repeated_on_next_turn(self) -> None:
        history = [
            {"role": "user", "content": "我有些犹豫。"},
            {"role": "assistant", "content": "你最担心失去什么？"},
        ]
        with mock.patch.object(ssllm2._ENDING_RANDOM, "random", return_value=0.1):
            policy = ssllm2._select_dialogue_ending_policy(history)
        self.assertEqual(ssllm2.DECLARATIVE_ENDING_POLICY, policy)

    def test_each_persona_defines_a_distinct_self_introduction(self) -> None:
        persona_root = PROJECT_ROOT / "characters"
        su_shi = (persona_root / "su_shi" / "persona.md").read_text(encoding="utf-8")
        li_bai = (persona_root / "li_bai" / "persona.md").read_text(encoding="utf-8")
        li_qingzhao = (persona_root / "li_qingzhao" / "persona.md").read_text(encoding="utf-8")

        self.assertIn("绝不能只说“我是苏轼”", su_shi)
        self.assertIn("温度、松弛和一点自然的幽默", su_shi)
        self.assertIn("先留意人被哪一件具体的事拧住了", su_shi)
        self.assertIn("人物味道不等于黄州", su_shi)
        self.assertIn("对话不靠反问维持", su_shi)
        self.assertIn("不是在台上讲苏轼的一生", su_shi)
        self.assertIn("不主动讲黄州、贬谪、诗词、旧事和人生哲理", su_shi)
        self.assertIn("否则不讲故事、不讲履历", su_shi)
        self.assertIn("绝不能只说“我是李白”", li_bai)
        self.assertIn("开阔的节奏、鲜明的判断和自然的想象", li_bai)
        self.assertIn("先看一个人的心气和选择", li_bai)
        self.assertIn("不要把云、月、风、山河、天地当作万能填充", li_bai)
        self.assertIn("避免“快意恩仇”", li_bai)
        self.assertIn("不得说“如今漂泊江湖”", li_bai)
        self.assertIn("不要习惯性补一句“你怎么看”", li_bai)
        self.assertIn("最近三轮若已经谈过相同或相近的问题", li_bai)
        self.assertIn("不要把“诗是心迹，不是摆设”", li_bai)
        self.assertIn("最近三轮说过的功能不得再选", li_bai)
        self.assertIn("不是在朗诵、演讲或讲述李白传奇", li_bai)
        self.assertIn("不把日常问题拔高成山河天地般的大话", li_bai)
        self.assertIn("否则不讲旧事、不谈宏大人生", li_bai)
        self.assertIn("绝不能只说“我是李清照”", li_qingzhao)
        self.assertIn("细密的观察、清醒的判断", li_qingzhao)
        self.assertIn("先分清事实、措辞和感受", li_qingzhao)
        self.assertIn("最好落到一句可以说出口的话", li_qingzhao)
        self.assertIn("不得说成“字清照”", li_qingzhao)
        self.assertIn("不要每次回答后再抛一个问题", li_qingzhao)
        self.assertIn("上一轮已经让用户列事实", li_qingzhao)
        self.assertIn("不要反复用“这句话太含混”", li_qingzhao)
        self.assertIn("最近三轮用过的检查点不得重复", li_qingzhao)
        self.assertIn("不是在作人物独白、讲述身世或借愁绪抒情", li_qingzhao)
        self.assertIn("不主动讲南渡、旧事、词作、花酒、离愁", li_qingzhao)
        self.assertIn("否则不追忆身世、不借往事说教", li_qingzhao)

    def test_production_wires_exact_history_and_character_examples(self) -> None:
        source = (PROJECT_ROOT / "test_main.py").read_text(encoding="utf-8")
        self.assertIn("max_message_turns = 3", source)
        self.assertIn("style_examples=character.style_examples()", source)
        self.assertIn('{"role": "user", "content": bart_res}', source)
        self.assertIn('{"role": "assistant", "content": full_answer}', source)
        self.assertNotIn("max_message_turns = 0", source)

    def test_startup_warms_each_character_prefix_with_rollback_switch(self) -> None:
        source = (PROJECT_ROOT / "test_main.py").read_text(encoding="utf-8")
        self.assertIn('"LLM_PREFIX_WARMUP", "1"', source)
        self.assertIn('(\"su_shi\", \"li_bai\", \"li_qingzhao\")', source)
        self.assertIn("ssllm2.warmup_character_prefixes(warmup_characters)", source)

    def test_li_bai_and_li_qingzhao_have_broad_style_pools(self) -> None:
        for character_id in ("li_bai", "li_qingzhao"):
            path = PROJECT_ROOT / "characters" / character_id / "style_examples.json"
            examples = json.loads(path.read_text(encoding="utf-8"))
            answers = [item["assistant"].strip() for item in examples]
            openings = {answer[:8] for answer in answers}
            self.assertGreaterEqual(len(examples), 12)
            self.assertEqual(len(answers), len(set(answers)))
            self.assertGreaterEqual(len(openings), 10)

    def test_style_examples_are_real_few_shot_turns(self) -> None:
        examples = [{"user": "样例问题", "assistant": "有角色判断的样例回答。"}]
        messages, _ = ssllm2._fit_messages(
            "当前问题", [], "", "人物 persona", "", examples
        )
        self.assertEqual("样例问题", messages[-4]["content"])
        self.assertEqual("user", messages[-4]["role"])
        self.assertEqual("有角色判断的样例回答。", messages[-3]["content"])
        self.assertEqual("assistant", messages[-3]["role"])
        self.assertEqual(ssllm2.STYLE_EXAMPLE_BOUNDARY_POLICY, messages[-2]["content"])
        self.assertIn("不是本次会话历史", messages[-2]["content"])
        self.assertEqual("当前问题", messages[-1]["content"])

    def test_style_examples_skip_same_question_and_cap_each_turn(self) -> None:
        examples = [
            {"user": "当前问题！", "assistant": "不能直接泄露的样例答案。"},
            {"user": "样例甲", "assistant": "回答甲。"},
            {"user": "样例乙", "assistant": "回答乙。"},
            {"user": "样例丙", "assistant": "回答丙。"},
        ]
        messages, _ = ssllm2._fit_messages(
            "当前问题", [], "", "人物 persona", "", examples
        )
        example_users = [
            message["content"]
            for message in messages[:-1]
            if message["role"] == "user"
        ]
        self.assertEqual(2, len(example_users))
        self.assertNotIn("当前问题！", example_users)
        self.assertTrue(set(example_users).issubset({"样例甲", "样例乙", "样例丙"}))

    def test_sampling_defaults_allow_wording_variation(self) -> None:
        self.assertGreaterEqual(ssllm2.LLM_TEMPERATURE, 0.55)
        self.assertGreater(ssllm2.LLM_FREQUENCY_PENALTY, 0)
        self.assertGreater(ssllm2.LLM_PRESENCE_PENALTY, 0)

    def test_recent_history_adds_semantic_variation_policy(self) -> None:
        history = [
            {"role": "user", "content": "我该怎么办？"},
            {"role": "assistant", "content": "先把念头写下来。"},
        ]
        messages, _ = ssllm2._fit_messages(
            "还是很焦虑，怎么办？", history, "", "人物 persona", ""
        )
        self.assertEqual(ssllm2.SHORT_TERM_VARIATION_POLICY, messages[-2]["content"])
        self.assertEqual("system", messages[-2]["role"])
        self.assertIn("核心判断或实际动作至少有一项真正变化", messages[-2]["content"])
        self.assertIn("不得与最近任一人物回答逐字相同", messages[-2]["content"])
        self.assertIn("句法骨架也属于重复", messages[-2]["content"])
        self.assertIn("本规则不得增加回答篇幅", messages[-2]["content"])

    def test_no_variation_policy_without_assistant_history(self) -> None:
        messages, _ = ssllm2._fit_messages("你好", [], "", "人物 persona", "")
        self.assertFalse(
            any(message.get("content") == ssllm2.SHORT_TERM_VARIATION_POLICY for message in messages)
        )

    def test_social_route_keeps_short_term_summary(self) -> None:
        context = rag_client._build_context(
            {
                "route": "social",
                "knowledge": [],
                "memories": [],
                "session_summary": "用户刚才已经得到过写下念头这一建议。",
            }
        )
        self.assertIn("本次连接短期摘要", context)
        self.assertIn("写下念头", context)


if __name__ == "__main__":
    unittest.main()
