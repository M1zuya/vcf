#!/usr/bin/env python3
import importlib.util
import json
import statistics
import time
import urllib.request

SPEC = importlib.util.spec_from_file_location(
    "ssllm2", "/home/houkunchi/project/new_vcf/ssllm2.py"
)
ssllm2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ssllm2)

SYSTEM = ssllm2.SYSTEM_PROMPT["content"]
PRE = ssllm2.pre_history[0]["content"]
PUNCT = set("。，？！,?:;!\n")

CASES = [
    ("identity", "你是谁？"),
    ("comfort", "你现在以苏轼口吻安慰一个失意的人，只说一句。"),
    ("fact", "苏轼号什么？只答一句。"),
    ("modern", "手机是什么？只回一句。"),
]

TARGETS = [
    ("ollama-qwen7b", "http://127.0.0.1:11435/v1/chat/completions", "qwen:7b"),
    ("vllm-qwen25-7b", "http://127.0.0.1:18081/v1/chat/completions", "qwen2.5-7b-instruct"),
]


def call_once(url, model, prompt, max_tokens=96):
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "assistant", "content": PRE},
            {"role": "user", "content": prompt},
        ],
        "stream": True,
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    first = None
    first_segment = None
    text = ""
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            delta = obj.get("choices", [{}])[0].get("delta", {}).get("content", "") or ""
            if not delta:
                continue
            now = time.perf_counter()
            if first is None:
                first = now
            text += delta
            if first_segment is None and len(text.strip()) > 1 and any(ch in PUNCT for ch in text):
                first_segment = now
    t1 = time.perf_counter()
    return {
        "ttft_ms": round((first - t0) * 1000, 1) if first else None,
        "ttfp_ms": round((first_segment - t0) * 1000, 1) if first_segment else None,
        "total_ms": round((t1 - t0) * 1000, 1),
        "text": text.strip().replace("\n", " ")[:180],
    }


def percentile(values, q):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return values[min(len(values) - 1, int(round((len(values) - 1) * q)))]


def main():
    for name, url, model in TARGETS:
        rows = []
        print(f"### {name}")
        for _ in range(2):
            print("warmup", call_once(url, model, "只回答：好。", 16))
        for case, prompt in CASES:
            for rep in range(3):
                row = call_once(url, model, prompt)
                row.update(case=case, rep=rep + 1)
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False))
                time.sleep(0.12)
        print(
            "SUMMARY",
            json.dumps(
                {
                    "target": name,
                    "n": len(rows),
                    "ttft_p50": percentile([r["ttft_ms"] for r in rows], 0.5),
                    "ttft_p95": percentile([r["ttft_ms"] for r in rows], 0.95),
                    "ttfp_p50": percentile([r["ttfp_ms"] for r in rows], 0.5),
                    "ttfp_p95": percentile([r["ttfp_ms"] for r in rows], 0.95),
                    "ttfp_under_500": sum(1 for r in rows if r["ttfp_ms"] and r["ttfp_ms"] <= 500),
                },
                ensure_ascii=False,
            ),
        )


if __name__ == "__main__":
    main()
