"""Runtime and cost metrics for efficiency analysis."""

from __future__ import annotations

import statistics
from typing import Any


def compute_runtime_stats(latencies: list[float]) -> dict[str, float]:
    """Compute latency statistics from a list of latency values (ms)."""
    if not latencies:
        return {"mean": 0, "median": 0, "p90": 0, "p95": 0, "min": 0, "max": 0}
    s = sorted(latencies)
    n = len(s)
    return {
        "mean": statistics.mean(s),
        "median": statistics.median(s),
        "p90": s[int(n * 0.9)] if n > 1 else s[0],
        "p95": s[int(n * 0.95)] if n > 1 else s[0],
        "min": s[0],
        "max": s[-1],
    }


def aggregate_runtime(per_query: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate runtime info across queries."""
    parse_latencies = [q.get("parse_latency_ms", 0) for q in per_query]
    exec_latencies = [q.get("exec_latency_ms", 0) for q in per_query]
    total_latencies = [p + e for p, e in zip(parse_latencies, exec_latencies)]

    n_valid = sum(1 for q in per_query if q.get("parse_success", False))
    n_success = sum(1 for q in per_query if q.get("retrieval_success", False))
    total_time_s = sum(total_latencies) / 1000.0

    return {
        "parse_latency": compute_runtime_stats(parse_latencies),
        "exec_latency": compute_runtime_stats(exec_latencies),
        "total_latency": compute_runtime_stats(total_latencies),
        "queries_per_second": len(per_query) / total_time_s if total_time_s > 0 else 0,
        "cost_per_valid_query_ms": (
            sum(parse_latencies) / n_valid if n_valid > 0 else 0
        ),
        "cost_per_successful_retrieval_ms": (
            sum(total_latencies) / n_success if n_success > 0 else 0
        ),
    }
