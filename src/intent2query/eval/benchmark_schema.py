"""Benchmark schema and loader for NL-DSL-retrieval evaluation.

Defines the benchmark format and provides loading utilities.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class BenchmarkExample:
    """One benchmark example with NL query, gold DSL, and gold retrieval labels."""

    query_id: str
    nl_query: str
    gold_dsl: Optional[dict[str, Any]] = None
    query_category: str = "other"
    difficulty: str = "medium"  # easy, medium, hard
    requires_map: bool = False
    requires_pairwise: bool = False
    requires_temporal: bool = False
    requires_macro: bool = True
    positive_scene_ids: list[str] = field(default_factory=list)
    hard_negative_scene_ids: list[str] = field(default_factory=list)
    paraphrases: list[str] = field(default_factory=list)
    intent_group: Optional[str] = None
    is_paraphrase: bool = False
    canonical_query_id: Optional[str] = None
    notes: str = ""


def load_benchmark(path: str | Path) -> list[BenchmarkExample]:
    """Load benchmark examples from a JSON or JSONL file."""
    path = Path(path)
    text = path.read_text()

    if path.suffix == ".jsonl":
        data = [json.loads(line) for line in text.strip().split("\n") if line.strip()]
    else:
        data = json.loads(text)
        if not isinstance(data, list):
            data = [data]

    return [_parse_example(d) for d in data]


def _parse_example(d: dict[str, Any]) -> BenchmarkExample:
    return BenchmarkExample(
        query_id=d.get("query_id", d.get("id", "")),
        nl_query=d.get("nl_query", d.get("nl", "")),
        gold_dsl=d.get("gold_dsl"),
        query_category=d.get("query_category", d.get("category", "other")),
        difficulty=d.get("difficulty", "medium"),
        requires_map=d.get("requires_map", False),
        requires_pairwise=d.get("requires_pairwise", False),
        requires_temporal=d.get("requires_temporal", False),
        requires_macro=d.get("requires_macro", True),
        positive_scene_ids=d.get("positive_scene_ids", []),
        hard_negative_scene_ids=d.get("hard_negative_scene_ids", []),
        paraphrases=d.get("paraphrases", []),
        intent_group=d.get("intent_group"),
        is_paraphrase=d.get("is_paraphrase", False),
        canonical_query_id=d.get("canonical_query_id"),
        notes=d.get("notes", ""),
    )


def filter_benchmark(
    examples: list[BenchmarkExample],
    *,
    category: Optional[str] = None,
    difficulty: Optional[str] = None,
    requires_map: Optional[bool] = None,
    requires_temporal: Optional[bool] = None,
    requires_pairwise: Optional[bool] = None,
) -> list[BenchmarkExample]:
    """Filter benchmark examples by attributes."""
    result = list(examples)
    if category is not None:
        result = [e for e in result if e.query_category == category]
    if difficulty is not None:
        result = [e for e in result if e.difficulty == difficulty]
    if requires_map is not None:
        result = [e for e in result if e.requires_map == requires_map]
    if requires_temporal is not None:
        result = [e for e in result if e.requires_temporal == requires_temporal]
    if requires_pairwise is not None:
        result = [e for e in result if e.requires_pairwise == requires_pairwise]
    return result
