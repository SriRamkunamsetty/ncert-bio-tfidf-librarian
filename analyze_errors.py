"""Post-hoc diagnostic analyzer for Task 05 evaluation reports.

Strictly reads evaluation outputs AFTER ranking is finished (never imported
by retrieve.py). Reports per-class and per-difficulty Page Recall@K, lists
best/late/missed answerable questions, and optionally compares two runs
(e.g. TF-IDF vs BM25).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_jsonl_map(path: Path, key: str = "question_id") -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            records[row[key]] = row
    return records


def summarize_by_group(
    per_question: list[dict[str, Any]],
    metadata: dict[str, dict[str, Any]],
    field: str,
) -> dict[str, dict[str, float | int]]:
    buckets: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in per_question:
        if not row.get("answerable"):
            continue
        qid = row["question_id"]
        label = str(metadata.get(qid, {}).get(field, "unknown"))
        buckets[label].append(row["page_recall"])

    summary: dict[str, dict[str, float | int]] = {}
    for label in sorted(buckets):
        items = buckets[label]
        n = len(items)
        summary[label] = {
            "count": n,
            "r1": sum(item["1"] for item in items) / n,
            "r3": sum(item["3"] for item in items) / n,
            "r5": sum(item["5"] for item in items) / n,
            "r10": sum(item["10"] for item in items) / n,
        }
    return summary


def first_hit_ranks(
    passage_ids: list[str],
    passages: dict[str, dict[str, Any]],
    gold_pages: set[str],
) -> dict[str, int]:
    found: dict[str, int] = {}
    for rank, pid in enumerate(passage_ids, start=1):
        for page_id in passages[pid]["source_page_ids"]:
            if page_id in gold_pages and page_id not in found:
                found[page_id] = rank
    return found


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze Page Recall@K evaluation reports post-hoc.")
    parser.add_argument("--report", type=Path, required=True, help="Primary evaluation JSON report.")
    parser.add_argument("--passages", type=Path, required=True, help="Passages JSONL used in the run.")
    parser.add_argument("--results", type=Path, required=True, help="Results JSONL produced by retriever.")
    parser.add_argument("--questions", type=Path, required=True, help="Benchmark questions JSONL.")
    parser.add_argument("--qrels", type=Path, required=True, help="Benchmark qrels JSONL.")
    parser.add_argument("--metadata", type=Path, default=None, help="Optional benchmark metadata JSONL.")
    parser.add_argument("--compare-report", type=Path, default=None, help="Optional second report to compare.")
    parser.add_argument("--compare-label", type=str, default="Compare", help="Label for second report.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    passages = _load_jsonl_map(args.passages, key="passage_id")
    results = _load_jsonl_map(args.results)
    questions = _load_jsonl_map(args.questions)
    qrels = _load_jsonl_map(args.qrels)
    metadata = _load_jsonl_map(args.metadata) if args.metadata else {}

    print("=== OVERALL RECALL ===")
    print(
        f"Answerable={report['answerable_questions']} "
        f"Excluded={report['unanswerable_questions_excluded']} "
        f"Missing={report['missing_retrieval_results']}"
    )
    overall = report["overall_page_recall"]
    print(f"R@1={overall['1']:.4f}  R@3={overall['3']:.4f}  R@5={overall['5']:.4f}  R@10={overall['10']:.4f}")

    if args.compare_report:
        cmp_rep = json.loads(args.compare_report.read_text(encoding="utf-8"))
        co = cmp_rep["overall_page_recall"]
        print(
            f"[{args.compare_label}] "
            f"R@1={co['1']:.4f} ({co['1'] - overall['1']:+.4f})  "
            f"R@3={co['3']:.4f} ({co['3'] - overall['3']:+.4f})  "
            f"R@5={co['5']:.4f} ({co['5'] - overall['5']:+.4f})  "
            f"R@10={co['10']:.4f} ({co['10'] - overall['10']:+.4f})"
        )

    per_q = report["per_question"]
    if metadata:
        for field in ("class", "difficulty"):
            print(f"\n=== BREAKDOWN BY {field.upper()} ===")
            for label, stats in summarize_by_group(per_q, metadata, field).items():
                print(
                    f"  {label:<12} n={stats['count']:<3} "
                    f"R@1={stats['r1']:.4f}  R@3={stats['r3']:.4f}  R@5={stats['r5']:.4f}  R@10={stats['r10']:.4f}"
                )

    answerable = [row for row in per_q if row.get("answerable")]
    missed = [row for row in answerable if row["page_recall"]["10"] == 0.0]
    late = [row for row in answerable if row["page_recall"]["1"] == 0.0 and row["page_recall"]["10"] > 0.0]
    partial = [row for row in answerable if 0.0 < row["page_recall"]["10"] < 1.0]
    empty_results = [qid for qid, r in results.items() if not r["passage_ids"]]

    print(
        f"\n=== DIAGNOSTICS ===\n"
        f"Missed@10={len(missed)}  LateHit(R@1=0, R@10>0)={len(late)}  "
        f"Partial@10={len(partial)}  EmptyLists={len(empty_results)}"
    )

    print("\n--- MISSED AT K=10 ---")
    for row in missed[:8]:
        qid = row["question_id"]
        gold = qrels[qid]["relevant_page_ids"]
        top_pids = results[qid]["passage_ids"][:3]
        top_pages = [passages[p]["source_page_ids"] for p in top_pids]
        print(f"  {qid} | gold={gold} | top3_pages={top_pages} | Q={questions[qid]['question']}")

    print("\n--- LATE HITS (R@1=0, R@10>0) ---")
    for row in late[:8]:
        qid = row["question_id"]
        gold = set(qrels[qid]["relevant_page_ids"])
        ranks = first_hit_ranks(results[qid]["passage_ids"], passages, gold)
        print(
            f"  {qid} | R@1={row['page_recall']['1']:.4f} R@10={row['page_recall']['10']:.4f} "
            f"| first_ranks={ranks} | gold={sorted(gold)} | Q={questions[qid]['question']}"
        )

    print("\n--- PARTIAL HITS (0 < R@10 < 1) ---")
    for row in partial[:8]:
        qid = row["question_id"]
        gold = set(qrels[qid]["relevant_page_ids"])
        ranks = first_hit_ranks(results[qid]["passage_ids"], passages, gold)
        print(
            f"  {qid} | R@1={row['page_recall']['1']:.4f} R@10={row['page_recall']['10']:.4f} "
            f"| first_ranks={ranks} | gold={sorted(gold)} | Q={questions[qid]['question']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
