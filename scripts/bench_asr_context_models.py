"""Benchmark production and contextual FunASR models on the same recordings."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import time
import wave
from collections import defaultdict
from datetime import datetime
from pathlib import Path


MODEL_SPECS = {
    "sensevoice": {
        "model": "iic/SenseVoiceSmall",
        "supports_hotword": False,
    },
    "contextual_paraformer": {
        "model": "iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404",
        "supports_hotword": True,
    },
    "seaco_paraformer": {
        "model": "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
        "supports_hotword": True,
    },
}

_CONTENT_RE = re.compile(r"[\u3400-\u9fffA-Za-z0-9]")


def normalize_text(text: str) -> str:
    text = re.sub(r"<\|.*?\|>|<.*?>", "", text or "")
    return "".join(_CONTENT_RE.findall(text)).lower()


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def audio_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wav_file:
        return wav_file.getnframes() / wav_file.getframerate()


def extract_text(result: object) -> str:
    if isinstance(result, list) and result:
        result = result[0]
    if isinstance(result, dict):
        return str(result.get("text", ""))
    if isinstance(result, (tuple, list)) and result:
        return str(result[0])
    return str(result or "")


def process_gpu_memory_mib() -> float | None:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    total = 0.0
    found = False
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2 and parts[0] == str(os.getpid()):
            total += float(parts[1])
            found = True
    return total if found else None


def load_manifest(path: Path) -> list[dict[str, object]]:
    samples = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        item = json.loads(line)
        item["audio_path"] = (path.parent / str(item["audio"])).resolve()
        if not item["audio_path"].exists():
            raise FileNotFoundError(f"manifest line {line_number}: {item['audio_path']}")
        samples.append(item)
    if not samples:
        raise ValueError("manifest contains no samples")
    return samples


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    latencies = [float(row["latency_sec"]) for row in rows]
    total_edits = sum(int(row["edit_distance"]) for row in rows)
    total_chars = sum(int(row["reference_chars"]) for row in rows)
    categories: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        categories[str(row["category"])].append(row)
    category_summary = {}
    for category, category_rows in categories.items():
        edits = sum(int(row["edit_distance"]) for row in category_rows)
        chars = sum(int(row["reference_chars"]) for row in category_rows)
        category_summary[category] = {
            "samples": len(category_rows),
            "cer": edits / max(chars, 1),
            "exact_match_rate": sum(bool(row["exact_match"]) for row in category_rows)
            / len(category_rows),
        }
    return {
        "samples": len(rows),
        "cer": total_edits / max(total_chars, 1),
        "exact_match_rate": sum(bool(row["exact_match"]) for row in rows) / len(rows),
        "latency_p50_sec": statistics.median(latencies),
        "latency_p95_sec": percentile(latencies, 0.95),
        "latency_max_sec": max(latencies),
        "rtf_median": statistics.median(float(row["rtf"]) for row in rows),
        "categories": category_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODEL_SPECS), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--hotwords", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/asr_context/results"))
    args = parser.parse_args()

    import torch
    from funasr import AutoModel

    samples = load_manifest(args.manifest.resolve())
    hotword_text = ""
    if args.hotwords:
        hotword_text = " ".join(
            line.strip()
            for line in args.hotwords.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )

    spec = MODEL_SPECS[args.model]
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    load_started = time.perf_counter()
    model = AutoModel(
        model=spec["model"],
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        device=args.device,
        disable_update=True,
        disable_pbar=True,
    )
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    load_sec = time.perf_counter() - load_started
    model_process_gpu_mib = process_gpu_memory_mib()

    # Exclude first-call setup from latency statistics.
    warmup_kwargs = {
        "input": str(samples[0]["audio_path"]),
        "cache": {},
        "batch_size_s": 60,
        "merge_vad": True,
        "merge_length_s": 15,
    }
    if args.model == "sensevoice":
        warmup_kwargs.update(language="auto", use_itn=True)
    # Keep warmup context-free. Contextual models can retain encoded hotwords
    # between calls, which would otherwise contaminate the baseline condition.
    model.generate(**warmup_kwargs)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()

    conditions = ["baseline"]
    if bool(spec["supports_hotword"]) and hotword_text:
        conditions.append("hotword")

    all_rows: list[dict[str, object]] = []
    summaries = {}
    for condition in conditions:
        rows = []
        for sample in samples:
            kwargs = {
                "input": str(sample["audio_path"]),
                "cache": {},
                "batch_size_s": 60,
                "merge_vad": True,
                "merge_length_s": 15,
            }
            if args.model == "sensevoice":
                kwargs.update(language="auto", use_itn=True)
            elif condition == "hotword":
                kwargs["hotword"] = hotword_text
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            started = time.perf_counter()
            result = model.generate(**kwargs)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            latency_sec = time.perf_counter() - started
            hypothesis = extract_text(result)
            normalized_hypothesis = normalize_text(hypothesis)
            normalized_reference = normalize_text(str(sample["reference"]))
            distance = edit_distance(normalized_reference, normalized_hypothesis)
            duration_sec = audio_duration(Path(sample["audio_path"]))
            row = {
                "id": sample["id"],
                "category": sample["category"],
                "audio": sample["audio"],
                "reference": sample["reference"],
                "hypothesis": hypothesis,
                "normalized_hypothesis": normalized_hypothesis,
                "condition": condition,
                "latency_sec": latency_sec,
                "audio_duration_sec": duration_sec,
                "rtf": latency_sec / max(duration_sec, 0.001),
                "edit_distance": distance,
                "reference_chars": len(normalized_reference),
                "exact_match": normalized_hypothesis == normalized_reference,
            }
            rows.append(row)
            all_rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        summaries[condition] = summarize(rows)

    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
        peak_allocated_mib = torch.cuda.max_memory_allocated() / 1024**2
        peak_reserved_mib = torch.cuda.max_memory_reserved() / 1024**2
    else:
        peak_allocated_mib = None
        peak_reserved_mib = None

    report = {
        "created_at": datetime.now().astimezone().isoformat(),
        "model_key": args.model,
        "model_id": spec["model"],
        "device": args.device,
        "manifest": str(args.manifest.resolve()),
        "hotwords": hotword_text.split(),
        "load_sec": load_sec,
        "model_process_gpu_mib": model_process_gpu_mib,
        "torch_peak_allocated_mib": peak_allocated_mib,
        "torch_peak_reserved_mib": peak_reserved_mib,
        "summaries": summaries,
        "rows": all_rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{args.model}_{datetime.now():%Y%m%d_%H%M%S}.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("REPORT " + str(output_path.resolve()), flush=True)
    print("SUMMARY " + json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
