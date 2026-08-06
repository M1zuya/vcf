from asr_context_correction import (
    ASRCorrection,
    assess_asr_for_clarification,
    correct_asr_with_recent_reply,
    get_asr_clarification_reply,
)


def main():
    correction = correct_asr_with_recent_reply(
        "深度深度。",
        "常记溪亭日暮，沉醉不知归路。兴尽晚回舟，误入藕花深处。争渡，争渡，惊起一滩鸥鹭。",
    )
    assert correction.changed
    assert correction.text == "争渡争渡"
    assert correction.reason == "corrected_unique_high_confidence"
    assert correction.candidate == "争渡争渡"
    assert correction.candidates[0][0] == "争渡争渡"
    log_record = correction.as_log_record("深度深度。")
    assert log_record["raw"] == "深度深度。"
    assert log_record["corrected"] == "争渡争渡"
    assert log_record["candidates"][0]["text"] == "争渡争渡"

    homophone = correct_asr_with_recent_reply(
        "明月几时游？",
        "明月几时有？把酒问青天。",
    )
    assert homophone.changed
    assert homophone.text == "明月几时有"

    unrelated = correct_asr_with_recent_reply(
        "深度学习",
        "争渡，争渡，惊起一滩鸥鹭。",
    )
    assert not unrelated.changed
    assert unrelated.text == "深度学习"
    assert unrelated.reason in {"below_threshold", "no_eligible_candidate"}

    no_context = correct_asr_with_recent_reply("深度深度", "")
    assert not no_context.changed
    assert no_context.reason == "no_recent_assistant_context"

    assert assess_asr_for_clarification("").required
    assert assess_asr_for_clarification(".").reason == "no_content"
    assert assess_asr_for_clarification("う。").reason == "garbled_script"
    assert assess_asr_for_clarification("이수세요.").reason == "garbled_script"
    assert assess_asr_for_clarification("cover.").reason == "foreign_or_mixed_fragment"
    assert assess_asr_for_clarification("This is谁.").reason == "foreign_or_mixed_fragment"
    assert assess_asr_for_clarification("今。").reason == "isolated_fragment"
    assert not assess_asr_for_clarification("嗯。").required
    assert not assess_asr_for_clarification("1。", "你要几个？").required
    assert assess_asr_for_clarification("1。").required
    assert not assess_asr_for_clarification("这个观点虽然少见，但我同意。 ").required
    assert not assess_asr_for_clarification("工资太低，我想辞职。 ").required
    assert not assess_asr_for_clarification(
        correction.text,
        correction=correction,
    ).required

    ambiguous = ASRCorrection(
        "余好主",
        score=0.92,
        reason="ambiguous_candidates",
        threshold=0.90,
    )
    decision = assess_asr_for_clarification("余好主", correction=ambiguous)
    assert decision.required
    assert decision.reason == "ambiguous_context_candidates"

    borderline = ASRCorrection(
        "主一",
        score=0.885,
        reason="below_threshold",
        threshold=0.90,
    )
    decision = assess_asr_for_clarification("主一", correction=borderline)
    assert decision.required
    assert decision.reason == "uncertain_context_near_match"

    for character_id in ("su_shi", "li_bai", "li_qingzhao"):
        reply = get_asr_clarification_reply(character_id, variant=0)
        assert "再说" in reply
        assert reply.endswith("？")
    print("asr context correction tests passed")


if __name__ == "__main__":
    main()
