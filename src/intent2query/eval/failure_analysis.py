"""Structured failure categorization for parsing and retrieval."""

from __future__ import annotations

from typing import Any


# Parse failure categories
PARSE_FAILURES = (
    "schema_invalid",
    "undeclared_variable",
    "unknown_predicate",
    "malformed_interval",
    "arity_mismatch",
    "type_mismatch",
    "unsupported_concept",
    "semantic_contradiction",
    "repair_failed",
    "parser_abstained",
)

# Retrieval failure categories
RETRIEVAL_FAILURES = (
    "no_positive_retrieved",
    "overretrieval",
    "wrong_binding",
    "wrong_temporal_scope",
    "map_predicate_missing",
    "executor_error",
)


def classify_parse_failure(errors: list[str], warnings: list[str]) -> str:
    """Classify a parse failure into a category based on error messages."""
    error_text = " ".join(errors).lower()

    if "undeclared" in error_text or "variable" in error_text:
        return "undeclared_variable"
    if "unknown" in error_text and ("predicate" in error_text or "signal" in error_text or "macro" in error_text):
        return "unknown_predicate"
    if "interval" in error_text:
        return "malformed_interval"
    if "arity" in error_text or "expects" in error_text and "args" in error_text:
        return "arity_mismatch"
    if "type" in error_text and "invalid" in error_text:
        return "type_mismatch"
    if "contradiction" in error_text:
        return "semantic_contradiction"
    if "no predicate" in error_text or "no atoms" in error_text:
        return "parser_abstained"
    if "schema" in error_text or "kind" in error_text:
        return "schema_invalid"
    if "repair" in error_text:
        return "repair_failed"
    return "unsupported_concept"


def classify_retrieval_failure(
    retrieval_metrics: dict[str, Any],
    warnings: list[str],
) -> str:
    """Classify a retrieval failure."""
    tp = retrieval_metrics.get("tp", 0)
    fp = retrieval_metrics.get("fp", 0)
    fn = retrieval_metrics.get("fn", 0)
    warn_text = " ".join(warnings).lower()

    if tp == 0 and fn > 0:
        if "map" in warn_text or "zone" in warn_text:
            return "map_predicate_missing"
        return "no_positive_retrieved"
    if fp > 5 * max(tp, 1):
        return "overretrieval"
    if "executor" in warn_text or "error" in warn_text:
        return "executor_error"
    return "no_positive_retrieved"


def failure_summary(per_query: list[dict[str, Any]]) -> dict[str, int]:
    """Count failure categories across queries."""
    counts: dict[str, int] = {}
    for q in per_query:
        if not q.get("parse_success", True):
            cat = q.get("parse_failure_category", "unsupported_concept")
            counts[cat] = counts.get(cat, 0) + 1
        elif not q.get("retrieval_success", True):
            cat = q.get("retrieval_failure_category", "no_positive_retrieved")
            counts[cat] = counts.get(cat, 0) + 1
    return counts
