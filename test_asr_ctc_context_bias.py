import numpy as np

from asr_ctc_context_bias import rerank_with_ctc_context


class CharacterTokenizer:
    def __init__(self):
        self.ids = {char: index + 1 for index, char in enumerate("深度争渡你是谁")}

    def encode(self, text):
        return [self.ids[char] for char in text]


def posterior_for_echo(raw_probability: float, candidate_probability: float):
    tokenizer = CharacterTokenizer()
    raw = "深度深度"
    candidate = "争渡争渡"
    frames = []
    for raw_char, candidate_char in zip(raw, candidate):
        blank = np.full(len(tokenizer.ids) + 1, 1e-8, dtype=np.float32)
        blank[0] = 0.999
        blank /= blank.sum()
        frames.append(blank)

        token = np.full(len(tokenizer.ids) + 1, 1e-8, dtype=np.float32)
        token[tokenizer.ids[raw_char]] = raw_probability
        token[tokenizer.ids[candidate_char]] = candidate_probability
        token[0] = max(1e-5, 1.0 - raw_probability - candidate_probability)
        token /= token.sum()
        frames.append(token)
    return tokenizer, np.log(np.stack(frames))


def test_accepts_acoustically_plausible_context_echo():
    tokenizer, log_probs = posterior_for_echo(0.52, 0.45)
    decision = rerank_with_ctc_context(
        "深度深度",
        "她吟诵的是争渡争渡",
        log_probs,
        tokenizer,
    )
    assert decision.changed
    assert decision.text == "争渡争渡"
    assert decision.reason == "ctc_context_accepted"
    assert decision.acoustic_delta_per_token < 0
    assert decision.backend == "numpy_ctc"


def test_rejects_candidate_with_large_acoustic_loss():
    tokenizer, log_probs = posterior_for_echo(0.98, 1e-8)
    decision = rerank_with_ctc_context(
        "深度深度",
        "她吟诵的是争渡争渡",
        log_probs,
        tokenizer,
    )
    assert not decision.changed
    assert decision.text == "深度深度"
    assert decision.reason == "ctc_acoustic_rejected"
    assert not decision.fallback_allowed


def test_no_context_candidate_leaves_text_unchanged():
    tokenizer, log_probs = posterior_for_echo(0.52, 0.45)
    decision = rerank_with_ctc_context("你是谁", "争渡争渡", log_probs, tokenizer)
    assert not decision.changed
    assert decision.text == "你是谁"
    assert decision.reason.startswith("candidate_")


def test_log_record_is_json_serializable_shape():
    tokenizer, log_probs = posterior_for_echo(0.52, 0.45)
    record = rerank_with_ctc_context(
        "深度深度", "争渡争渡", log_probs, tokenizer
    ).as_log_record()
    assert record["raw"] == "深度深度"
    assert record["candidate"] == "争渡争渡"
    assert isinstance(record["elapsed_ms"], float)


if __name__ == "__main__":
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} CTC context tests passed")
