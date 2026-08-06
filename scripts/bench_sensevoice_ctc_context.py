"""Benchmark SenseVoice plus CTC context biasing on the recorded A/B corpus."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from asr_ctc_context_bias import rerank_with_ctc_context


POEM_CONTEXT = (
    "常记溪亭日暮，沉醉不知归路。兴尽晚回舟，误入藕花深处。"
    "争渡，争渡，惊起一滩鸥鹭。"
)
CONTENT_RE = re.compile(r"[\u3400-\u9fffA-Za-z0-9]")


def normalize(text: str) -> str:
    text = re.sub(r"<\|.*?\|>|<.*?>", "", text or "")
    return "".join(CONTENT_RE.findall(text)).lower()


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for index, left_char in enumerate(left, start=1):
        current = [index]
        for other_index, right_char in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                previous[other_index] + 1,
                previous[other_index - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1]


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def result_text(result) -> str:
    if isinstance(result, list) and result:
        result = result[0]
    if isinstance(result, dict):
        return normalize(str(result.get("text", "")))
    if isinstance(result, (tuple, list)) and result:
        return normalize(str(result[0]))
    return normalize(str(result or ""))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from funasr import AutoModel

    manifest = args.manifest.resolve()
    samples = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            item["audio_path"] = str((manifest.parent / item["audio"]).resolve())
            samples.append(item)

    model = AutoModel(
        model="iic/SenseVoiceSmall",
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        device=args.device,
        disable_update=True,
    )
    tokenizer = model.kwargs["tokenizer"]
    core_ctc = model.model.ctc

    # One unmeasured pass removes lazy CUDA initialisation from latency data.
    model.generate(
        input=samples[0]["audio_path"], cache={}, language="auto", use_itn=True,
        batch_size_s=60, merge_vad=True, merge_length_s=15,
    )

    rows = []
    for sample in samples:
        captures = []
        original = core_ctc.log_softmax

        def capture(values):
            output = original(values)
            captures.append(output.detach())
            return output

        started = time.perf_counter()
        core_ctc.log_softmax = capture
        try:
            result = model.generate(
                input=sample["audio_path"], cache={}, language="auto", use_itn=True,
                batch_size_s=60, merge_vad=True, merge_length_s=15,
            )
        finally:
            core_ctc.log_softmax = original
        raw = result_text(result)
        if len(captures) == 1:
            decision = rerank_with_ctc_context(
                raw, POEM_CONTEXT, captures[0][0, 4:, :], tokenizer
            )
            final = decision.text
        else:
            decision = None
            final = raw
        total_ms = (time.perf_counter() - started) * 1000.0
        reference = normalize(sample["reference"])
        row = {
            "id": sample["id"],
            "category": sample["category"],
            "reference": reference,
            "raw": raw,
            "final": final,
            "raw_edits": edit_distance(raw, reference),
            "final_edits": edit_distance(final, reference),
            "reference_chars": len(reference),
            "changed": bool(decision and decision.changed),
            "reason": decision.reason if decision else f"capture_count:{len(captures)}",
            "candidate": decision.candidate if decision else None,
            "ctc_ms": decision.elapsed_ms if decision else 0.0,
            "backend": decision.backend if decision else "none",
            "total_ms": total_ms,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    total_chars = sum(row["reference_chars"] for row in rows)
    general = [row for row in rows if row["category"] == "general"]
    context = [row for row in rows if row["category"] == "context"]
    summary = {
        "samples": len(rows),
        "raw_cer": sum(row["raw_edits"] for row in rows) / total_chars,
        "final_cer": sum(row["final_edits"] for row in rows) / total_chars,
        "context_raw_cer": sum(row["raw_edits"] for row in context)
            / sum(row["reference_chars"] for row in context),
        "context_final_cer": sum(row["final_edits"] for row in context)
            / sum(row["reference_chars"] for row in context),
        "general_false_changes": sum(row["changed"] for row in general),
        "changed": sum(row["changed"] for row in rows),
        "ctc_p50_ms": statistics.median(row["ctc_ms"] for row in rows),
        "ctc_p95_ms": percentile([row["ctc_ms"] for row in rows], 0.95),
        "total_p50_ms": statistics.median(row["total_ms"] for row in rows),
        "total_p95_ms": percentile([row["total_ms"] for row in rows], 0.95),
        "backends": sorted(set(row["backend"] for row in rows)),
    }
    report = {"summary": summary, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
