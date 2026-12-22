"""Export annotations to evaluation-ready formats.

Exports to:
  - scene_query_labels.jsonl (per-annotation records)
  - query_gold_sets.json (aggregated per-query positive/partial/negative sets)
  - witness_labels.jsonl (witness-only records for witness accuracy eval)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from annotation.db import AnnotationDB, Annotation


def export_all(db: AnnotationDB, output_dir: str | Path) -> None:
    """Export all annotations to evaluation-ready files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    annotations = db.list_all()
    export_labels_jsonl(annotations, out / "scene_query_labels.jsonl")
    export_gold_sets(annotations, out / "query_gold_sets.json")
    export_witnesses(annotations, out / "witness_labels.jsonl")
    print(f"Exported {len(annotations)} annotations to {out}/")


def export_labels_jsonl(annotations: list[Annotation], path: Path) -> None:
    """Export per-annotation records to JSONL."""
    with open(path, "w") as f:
        for ann in annotations:
            record = {
                "query_id": ann.query_id,
                "scene_id": ann.scene_id,
                "relevance_label": ann.relevance_label,
                "annotator_id": ann.annotator_id,
                "confidence": ann.confidence,
                "bound_agents": ann.bound_agents,
                "witness_time_start": ann.witness_time_start,
                "witness_time_end": ann.witness_time_end,
                "notes": ann.notes,
                "review_status": ann.review_status,
                "updated_at": ann.updated_at,
            }
            f.write(json.dumps(record) + "\n")


def export_gold_sets(annotations: list[Annotation], path: Path) -> None:
    """Export aggregated per-query gold sets."""
    by_query: dict[str, dict[str, list[str]]] = {}
    for ann in annotations:
        if ann.query_id not in by_query:
            by_query[ann.query_id] = {
                "positive_scene_ids": [],
                "partial_scene_ids": [],
                "negative_scene_ids": [],
            }
        q = by_query[ann.query_id]
        if ann.relevance_label == "exact":
            q["positive_scene_ids"].append(ann.scene_id)
        elif ann.relevance_label == "partial":
            q["partial_scene_ids"].append(ann.scene_id)
        elif ann.relevance_label == "negative":
            q["negative_scene_ids"].append(ann.scene_id)

    result = []
    for query_id, sets in sorted(by_query.items()):
        result.append({
            "query_id": query_id,
            **{k: sorted(v) for k, v in sets.items()},
        })

    with open(path, "w") as f:
        json.dump(result, f, indent=2)


def export_witnesses(annotations: list[Annotation], path: Path) -> None:
    """Export witness annotations for witness accuracy evaluation."""
    with open(path, "w") as f:
        for ann in annotations:
            if ann.bound_agents or ann.witness_time_start is not None:
                record = {
                    "query_id": ann.query_id,
                    "scene_id": ann.scene_id,
                    "witness": {
                        "bound_agents": ann.bound_agents,
                        "time_interval": (
                            [ann.witness_time_start, ann.witness_time_end]
                            if ann.witness_time_start is not None
                            else None
                        ),
                    },
                }
                f.write(json.dumps(record) + "\n")
