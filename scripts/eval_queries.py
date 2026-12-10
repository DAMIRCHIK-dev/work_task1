#!/usr/bin/env python
"""Evaluate semantic search accuracy (Hit@1, Hit@3, irrelevant ceiling) on eval/gold.json."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django  # noqa: E402

django.setup()

from services.normalization import normalize_uzbek_text  # noqa: E402
from services.search import SearchResult, search_documents  # noqa: E402


def _chunk_matches_gold(result: SearchResult, expected_page: int, expected_phrase: str) -> bool:
    if result.page_number != expected_page:
        return False
    norm_phrase = normalize_uzbek_text(expected_phrase).lower()
    norm_text = normalize_uzbek_text(result.text).lower()
    return norm_phrase in norm_text


def _phrase_in_chunk(result: SearchResult, expected_phrase: str | None) -> bool:
    if not expected_phrase:
        return False
    return normalize_uzbek_text(expected_phrase).lower() in normalize_uzbek_text(result.text).lower()


def run_evaluation(gold_path: Path, diagnose_id: int | None = None) -> int:
    items = json.loads(gold_path.read_text(encoding="utf-8"))

    relevant_count = 0
    hit_at_1 = 0
    hit_at_3 = 0
    q8_max_percent = 0.0
    q8_max_raw = 0.0

    for idx, item in enumerate(items):
        qid = item["id"]
        query = item["query"]
        is_irrelevant = bool(item.get("irrelevant"))
        expected_page = item.get("expected_page")
        expected_phrase = item.get("expected_phrase")

        t0 = time.perf_counter()
        results = search_documents(query, top_k=10)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        print(f"Q{qid}: \"{query}\" ({elapsed_ms:.1f} ms)")
        if not is_irrelevant:
            print(f"   Expected: page={expected_page}, phrase=\"{expected_phrase}\"")

        top3 = results[:3]
        for rank, res in enumerate(top3, start=1):
            has_phrase = _phrase_in_chunk(res, expected_phrase)
            snippet_preview = res.text[:95].replace("\n", " ")
            print(
                f"   #{rank}: page={res.page_number} | score={res.similarity_percent:.1f}% "
                f"(vec={res.raw_similarity:.4f}, kw={res.keyword_score:.4f}, eff={res.effective_score:.4f}) "
                f"| phrase_match={has_phrase} | \"{snippet_preview}...\""
            )

        if is_irrelevant:
            q8_max_percent = results[0].similarity_percent if results else 0.0
            q8_max_raw = results[0].raw_similarity if results else 0.0
        else:
            relevant_count += 1
            matched_1 = bool(top3) and _chunk_matches_gold(top3[0], expected_page, expected_phrase)
            matched_3 = any(_chunk_matches_gold(r, expected_page, expected_phrase) for r in top3)
            if matched_1:
                hit_at_1 += 1
            if matched_3:
                hit_at_3 += 1
            print(f"   -> Hit@1={'YES' if matched_1 else 'NO'} | Hit@3={'YES' if matched_3 else 'NO'}")

        if diagnose_id == qid:
            print(f"\n--- DIAGNOSE Q{qid} TOP-5 ---")
            for rank, res in enumerate(results[:5], start=1):
                has_phrase = _phrase_in_chunk(res, expected_phrase)
                print(
                    f"   Rank {rank}: chunk_id={res.chunk_id} page={res.page_number} "
                    f"vec={res.raw_similarity:.4f} kw={res.keyword_score:.4f} "
                    f"final={res.effective_score:.4f} ({res.similarity_percent:.1f}%) "
                    f"phrase_in_chunk={has_phrase}\n"
                    f"      TEXT: {res.text}"
                )
            print("--- END DIAGNOSE ---\n")

    print("=" * 68)
    print(
        f"SUMMARY: Hit@1 = {hit_at_1}/{relevant_count} ({(hit_at_1 / relevant_count) * 100:.1f}%) | "
        f"Hit@3 = {hit_at_3}/{relevant_count} ({(hit_at_3 / relevant_count) * 100:.1f}%) | "
        f"Query 8 max = {q8_max_percent:.1f}% (raw={q8_max_raw:.4f}, pass={'YES' if q8_max_percent < 30.0 else 'NO'})"
    )
    print("=" * 68)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Uzbek semantic search benchmark.")
    parser.add_argument(
        "--gold",
        type=Path,
        default=BASE_DIR / "eval" / "gold.json",
        help="Path to gold evaluation JSON.",
    )
    parser.add_argument(
        "--diagnose",
        type=int,
        default=None,
        help="Query ID to print detailed top-5 diagnostics for.",
    )
    args = parser.parse_args()
    raise SystemExit(run_evaluation(args.gold, diagnose_id=args.diagnose))


if __name__ == "__main__":
    main()
