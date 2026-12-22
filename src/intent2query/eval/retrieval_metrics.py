"""Retrieval metrics for DSL -> scene retrieval evaluation.

Measures precision, recall, F1, recall@k, nDCG@k, and end-to-end success.
All metrics are query-level, then macro-averaged across queries.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from intent2query.execution.witness import ExecutionResult


def compute_retrieval_metrics(
    results: list[ExecutionResult],
    positive_ids: set[str],
    *,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, Any]:
    """Compute retrieval metrics for one query.

    Args:
        results: ExecutionResult list from execute_query_batch.
        positive_ids: Gold positive scene IDs.
        ks: Values of k for recall@k.
    """
    if not positive_ids:
        return {
            "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "success": False, "matched_count": 0,
            **{f"recall_at_{k}": 0.0 for k in ks},
            "ndcg_at_10": 0.0,
        }

    # Sort matched by score descending for ranking metrics
    matched = [r for r in results if r.matched]
    matched_sorted = sorted(matched, key=lambda r: r.score, reverse=True)
    retrieved_ids = {r.scene_id for r in matched}
    ranked_ids = [r.scene_id for r in matched_sorted]

    # Precision, recall, F1
    tp = len(retrieved_ids & positive_ids)
    fp = len(retrieved_ids - positive_ids)
    fn = len(positive_ids - retrieved_ids)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Recall@k
    recall_at = {}
    for k in ks:
        top_k = set(ranked_ids[:k])
        hits = len(top_k & positive_ids)
        recall_at[f"recall_at_{k}"] = hits / len(positive_ids)

    # nDCG@10
    ndcg = _ndcg(ranked_ids, positive_ids, k=10)

    # Success: retrieved at least one positive, no catastrophic overretrieval
    overretrieval_ratio = fp / max(tp, 1) if tp > 0 else float("inf")
    success = tp > 0 and overretrieval_ratio < 10.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "success": success,
        "matched_count": len(matched),
        "tp": tp, "fp": fp, "fn": fn,
        **recall_at,
        "ndcg_at_10": ndcg,
    }


def _ndcg(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    """Compute nDCG@k with binary relevance."""
    dcg = 0.0
    for i, sid in enumerate(ranked[:k]):
        if sid in relevant:
            dcg += 1.0 / math.log2(i + 2)
    # Ideal DCG
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


def compute_witness_metrics(
    result: ExecutionResult,
    gold_binding: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Compute witness-level metrics for one matched scene.

    Args:
        result: Execution result with witness.
        gold_binding: Gold agent binding {var_name -> agent_id}.
    """
    if not result.witness:
        return {"has_witness": False}

    w = result.witness
    metrics: dict[str, Any] = {
        "has_witness": True,
        "score": w.score,
        "time_index": w.time_index,
        "num_evidence": len(w.evidence),
    }

    if gold_binding:
        correct = sum(
            1 for var, aid in gold_binding.items()
            if w.binding.get(var) == aid
        )
        total = len(gold_binding)
        metrics["binding_accuracy"] = correct / total if total > 0 else 0.0

    return metrics


def aggregate_retrieval_metrics(per_query: list[dict[str, Any]]) -> dict[str, float]:
    """Macro-average retrieval metrics across queries."""
    if not per_query:
        return {}
    keys = [
        "precision", "recall", "f1", "success",
        "recall_at_1", "recall_at_5", "recall_at_10", "ndcg_at_10",
    ]
    agg: dict[str, float] = {}
    n = len(per_query)
    for k in keys:
        vals = [q.get(k, 0) for q in per_query]
        agg[k] = sum(float(v) for v in vals) / n
    return agg
