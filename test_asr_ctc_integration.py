"""One-recording integration smoke test for the production ASR wrapper."""

from __future__ import annotations

import json
import sys

from asr_tts2 import asr


def main() -> None:
    audio_path = sys.argv[1]
    context = "常记溪亭日暮，沉醉不知归路。兴尽晚回舟，误入藕花深处。争渡，争渡，惊起一滩鸥鹭。"
    text, decision = asr(
        audio_path,
        context_text=context,
        return_context_decision=True,
    )
    assert decision.raw_text.rstrip("。") == "真堵真堵", decision.as_log_record()
    assert text == "争渡争渡", decision.as_log_record()
    assert decision.backend == "gpu_parallel_ctc", decision.as_log_record()
    print(json.dumps(decision.as_log_record(), ensure_ascii=False))


if __name__ == "__main__":
    main()
