#!/usr/bin/env python3
"""Merge annotation labels into the evaluation benchmark.

Reads human annotations from the SQLite DB (or exported gold sets)
and writes them into the benchmark JSON so the eval pipeline can
compute real retrieval metrics (precision, recall, F1, recall@k).

Usage:
    # From annotation DB directly:
    PYTHONPATH=src:. python annotation/merge_to_benchmark.py \
        --db annotation/data/labels.db \
        --benchmark benchmark/laddms.json \
        --output benchmark/laddms_labeled.json

    # From exported gold sets:
    PYTHONPATH=src:. python annotation/merge_to_benchmark.py \
        --gold-sets annotation/data/exports/query_gold_sets.json \
        --benchmark benchmark/laddms.json \
        --output benchmark/laddms_labeled.json

    # Then run eval with real labels:
    PYTHONPATH=src python -m intent2query.eval.run_eval \
        --benchmark benchmark/laddms_labeled.json \
        --modes rule --execute --scenes data/scenes_cache.pkl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def merge_from_db(
    db_path: str,
    benchmark_path: str,
    output_path: str,
    include_partial_as_positive: bool = False,
) -> None:
    """Merge labels from SQLite DB into benchmark JSON."""
    # Import here so the script works standalone
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from annotation.db import AnnotationDB

    db = AnnotationDB(db_path)
    benchmark = json.loads(Path(benchmark_path).read_text())

    # Build label sets from DB
    label_sets = _build_label_sets(db.list_all(), include_partial_as_positive)

    # Merge into benchmark
    merged = _merge(benchmark, label_sets)
    _write(merged, output_path)
    db.close()


def merge_from_gold_sets(
    gold_sets_path: str,
    benchmark_path: str,
    output_path: str,
    include_partial_as_positive: bool = False,
) -> None:
    """Merge labels from exported query_gold_sets.json into benchmark JSON."""
    gold_sets = json.loads(Path(gold_sets_path).read_text())
    benchmark = json.loads(Path(benchmark_path).read_text())

    # Convert gold_sets format to label_sets
    label_sets: dict[str, dict[str, list[str]]] = {}
    for entry in gold_sets:
        qid = entry["query_id"]
        positives = list(entry.get("positive_scene_ids", []))
        if include_partial_as_positive:
            positives.extend(entry.get("partial_scene_ids", []))
        label_sets[qid] = {
            "positive_scene_ids": sorted(set(positives)),
            "hard_negative_scene_ids": list(entry.get("negative_scene_ids", [])),
        }

    merged = _merge(benchmark, label_sets)
    _write(merged, output_path)


def _build_label_sets(
    annotations: list, include_partial: bool
) -> dict[str, dict[str, list[str]]]:
    """Group annotations into per-query positive/negative sets."""
    by_query: dict[str, dict[str, set[str]]] = {}
    for ann in annotations:
        if ann.query_id not in by_query:
            by_query[ann.query_id] = {"positive": set(), "negative": set()}
        if ann.relevance_label == "exact":
            by_query[ann.query_id]["positive"].add(ann.scene_id)
        elif ann.relevance_label == "partial" and include_partial:
            by_query[ann.query_id]["positive"].add(ann.scene_id)
        elif ann.relevance_label == "negative":
            by_query[ann.query_id]["negative"].add(ann.scene_id)

    return {
        qid: {
            "positive_scene_ids": sorted(sets["positive"]),
            "hard_negative_scene_ids": sorted(sets["negative"]),
        }
        for qid, sets in by_query.items()
    }


def _merge(
    benchmark: list[dict], label_sets: dict[str, dict[str, list[str]]]
) -> list[dict]:
    """Merge label sets into benchmark entries."""
    merged_count = 0
    for entry in benchmark:
        qid = entry.get("query_id", entry.get("id", ""))
        if qid in label_sets:
            labels = label_sets[qid]
            entry["positive_scene_ids"] = labels["positive_scene_ids"]
            entry["hard_negative_scene_ids"] = labels.get("hard_negative_scene_ids", [])
            merged_count += 1
            n_pos = len(labels["positive_scene_ids"])
            n_neg = len(labels.get("hard_negative_scene_ids", []))
            print(f"  {qid}: {n_pos} positive, {n_neg} negative")

    print(f"\nMerged labels for {merged_count}/{len(benchmark)} queries")

    # Report queries with no labels
    unlabeled = [
        e.get("query_id", e.get("id", ""))
        for e in benchmark
        if not e.get("positive_scene_ids")
    ]
    if unlabeled:
        print(f"Queries still without positive labels: {unlabeled}")

    return benchmark


def _write(benchmark: list[dict], output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(benchmark, f, indent=2)
    print(f"Wrote {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Merge annotation labels into evaluation benchmark"
    )
    parser.add_argument("--db", help="Path to annotation SQLite DB")
    parser.add_argument("--gold-sets", help="Path to exported query_gold_sets.json")
    parser.add_argument(
        "--benchmark", required=True,
        help="Path to benchmark JSON (e.g. benchmark/laddms.json)",
    )
    parser.add_argument(
        "--output", required=True,
        help="Path to write labeled benchmark JSON",
    )
    parser.add_argument(
        "--include-partial", action="store_true",
        help="Treat 'partial' labels as positive (default: only 'exact')",
    )
    args = parser.parse_args()

    if not args.db and not args.gold_sets:
        parser.error("Provide either --db or --gold-sets")

    if args.db:
        merge_from_db(args.db, args.benchmark, args.output, args.include_partial)
    else:
        merge_from_gold_sets(
            args.gold_sets, args.benchmark, args.output, args.include_partial
        )


if __name__ == "__main__":
    main()
