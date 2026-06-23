"""Offline evaluation of the retrieval layer.

Runs every labeled case in eval_set.json through the knowledge base and reports
top-1 accuracy (best match is exactly the expected solution) and top-3 accuracy
(an acceptable solution appears in the top three). Exits non-zero if top-1 falls
below the threshold so CI can gate regressions in retrieval quality.

Usage:
    python eval/evaluate.py [--min-top1 0.8]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running as `python eval/evaluate.py` from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.retrieval import KnowledgeBase  # noqa: E402

EVAL_PATH = Path(__file__).with_name("eval_set.json")


def run(min_top1: float) -> int:
    kb = KnowledgeBase.from_file()
    cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))["cases"]

    top1_hits = 0
    top3_hits = 0
    failures = []

    for case in cases:
        retrieved = kb.search(case["query"], top_k=3)
        ranked_ids = [r.solution.id for r in retrieved]
        top1 = ranked_ids[0] if ranked_ids else None
        acceptable = set(case.get("acceptable", [case["expected"]]))

        if top1 == case["expected"]:
            top1_hits += 1
        else:
            failures.append((case["query"], case["expected"], ranked_ids))

        if acceptable & set(ranked_ids[:3]):
            top3_hits += 1

    n = len(cases)
    top1_acc = top1_hits / n
    top3_acc = top3_hits / n

    print(f"Cases evaluated : {n}")
    print(f"Top-1 accuracy  : {top1_acc:.0%} ({top1_hits}/{n})")
    print(f"Top-3 accuracy  : {top3_acc:.0%} ({top3_hits}/{n})")
    if failures:
        print("\nTop-1 misses:")
        for query, expected, ranked in failures:
            print(f"  - {query!r}\n      expected {expected}, got {ranked}")

    if top1_acc < min_top1:
        print(f"\nFAIL: top-1 accuracy {top1_acc:.0%} is below threshold {min_top1:.0%}.")
        return 1
    print(f"\nPASS: top-1 accuracy meets threshold {min_top1:.0%}.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-top1", type=float, default=0.8)
    args = parser.parse_args()
    raise SystemExit(run(args.min_top1))
