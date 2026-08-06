"""Deterministic retrieval regression set for all three characters."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from .seed import seed_if_empty
from .store import RagStore


CASES = [
    ("su_shi", "乌台诗案后你去了哪里？", {"sushi-v2-wutai-huangzhou"}),
    ("su_shi", "你和子由是什么关系？", {"sushi-v2-family"}),
    ("su_shi", "大江东去写的是哪一首词？", {"sushi-v2-niannujiao"}),
    ("su_shi", "为什么自号东坡居士？", {"sushi-v2-dongpo-name"}),
    ("su_shi", "黄州寒食帖是什么作品？", {"sushi-v2-hanshi", "sushi-v2-arts"}),
    ("li_bai", "你的字和号是什么？", {"libai-v1-biography"}),
    ("li_bai", "供奉翰林是怎么回事？", {"libai-v1-hanlin"}),
    ("li_bai", "为什么大家称你为诗仙？", {"libai-v1-poet-immortal"}),
    ("li_bai", "你和杜甫有过怎样的交往？", {"libai-v1-dufu"}),
    ("li_bai", "天生我材必有用出自哪里？", {"libai-v1-jiangjinjiu"}),
    ("li_bai", "安能摧眉折腰事权贵出自哪里？", {"libai-v1-mengyou"}),
    ("li_bai", "你送孟浩然去广陵时写了什么？", {"libai-v1-menghaoran"}),
    ("li_qingzhao", "你的号是什么？", {"liqz-v1-biography"}),
    ("li_qingzhao", "你和赵明诚为什么收藏金石？", {"liqz-v1-jinshilu", "liqz-v1-jinshilu-text"}),
    ("li_qingzhao", "靖康之变后你的生活怎样？", {"liqz-v1-south-migration"}),
    ("li_qingzhao", "寻寻觅觅是哪一首词？", {"liqz-v1-shengshengman"}),
    ("li_qingzhao", "人比黄花瘦出自哪里？", {"liqz-v1-zuihuayin"}),
    ("li_qingzhao", "《金石录后序》记录了什么？", {"liqz-v1-jinshilu-text", "liqz-v1-jinshilu"}),
]


def run(db_path: str) -> dict:
    store = RagStore(db_path)
    seed_if_empty(store)
    rows = []
    latencies = []
    for character_id, query, expected in CASES:
        started = time.perf_counter()
        results = store.search_knowledge(character_id, query, limit=3)
        latencies.append((time.perf_counter() - started) * 1000)
        ids = [item["chunk_id"] for item in results]
        leaked = [item["character_id"] for item in results if item["character_id"] != store.resolve_knowledge_character_id(character_id)]
        rows.append({
            "character_id": character_id,
            "query": query,
            "expected": sorted(expected),
            "retrieved": ids,
            "hit_at_1": bool(ids and ids[0] in expected),
            "hit_at_3": bool(expected.intersection(ids[:3])),
            "cross_character_leak": bool(leaked),
        })
    return {
        "retrieval": store.retrieval_status(),
        "cases": len(rows),
        "hit_at_1": round(sum(row["hit_at_1"] for row in rows) / len(rows), 4),
        "hit_at_3": round(sum(row["hit_at_3"] for row in rows) / len(rows), 4),
        "cross_character_leaks": sum(row["cross_character_leak"] for row in rows),
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 2),
            "p95": round(sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)], 2),
            "cold": round(latencies[0], 2),
        },
        "failures": [row for row in rows if not row["hit_at_3"] or row["cross_character_leak"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=str(Path("data") / "rag.sqlite"))
    parser.add_argument("--min-hit-at-3", type=float, default=0.90)
    args = parser.parse_args()
    report = run(args.db)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["hit_at_3"] < args.min_hit_at_3 or report["cross_character_leaks"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
