"""Tests for the evaluation framework."""

import json
import pytest
from pathlib import Path

from intent2query.eval.benchmark_schema import (
    BenchmarkExample,
    load_benchmark,
    filter_benchmark,
)
from intent2query.eval.canonicalize import canonicalize_dsl, dsl_equal
from intent2query.eval.parse_metrics import (
    compute_parse_metrics,
    aggregate_parse_metrics,
    extract_atoms,
    extract_structure,
    extract_frame,
)
from intent2query.eval.retrieval_metrics import (
    compute_retrieval_metrics,
    aggregate_retrieval_metrics,
)
from intent2query.eval.failure_analysis import (
    classify_parse_failure,
    failure_summary,
)
from intent2query.eval.runtime_metrics import compute_runtime_stats, aggregate_runtime
from intent2query.execution.witness import ExecutionResult


# ---------------------------------------------------------------------------
# Benchmark schema tests
# ---------------------------------------------------------------------------

class TestBenchmarkSchema:
    def test_load_gold_benchmark(self):
        path = Path(__file__).parent.parent.parent / "benchmark" / "laddms.json"
        if not path.exists():
            pytest.skip("benchmark/laddms.json not found")
        examples = load_benchmark(path)
        assert len(examples) >= 10
        assert all(e.query_id for e in examples)
        assert all(e.nl_query for e in examples)

    def test_filter_by_category(self):
        examples = [
            BenchmarkExample(query_id="a", nl_query="x", query_category="unary_motion"),
            BenchmarkExample(query_id="b", nl_query="y", query_category="pairwise"),
        ]
        filtered = filter_benchmark(examples, category="unary_motion")
        assert len(filtered) == 1
        assert filtered[0].query_id == "a"

    def test_filter_by_difficulty(self):
        examples = [
            BenchmarkExample(query_id="a", nl_query="x", difficulty="easy"),
            BenchmarkExample(query_id="b", nl_query="y", difficulty="hard"),
        ]
        filtered = filter_benchmark(examples, difficulty="hard")
        assert len(filtered) == 1


# ---------------------------------------------------------------------------
# Canonicalization tests
# ---------------------------------------------------------------------------

class TestCanonicalization:
    def test_variable_renaming(self):
        d1 = {
            "bindings": [{"name": "V1", "type": "Vehicle"}],
            "body": {"kind": "EventAtom", "name": "moving", "args": ["V1"]},
        }
        d2 = {
            "bindings": [{"name": "X", "type": "Vehicle"}],
            "body": {"kind": "EventAtom", "name": "moving", "args": ["X"]},
        }
        assert dsl_equal(d1, d2)

    def test_and_order_invariant(self):
        d1 = {
            "bindings": [{"name": "V1", "type": "Vehicle"}],
            "body": {"kind": "And", "items": [
                {"kind": "EventAtom", "name": "moving", "args": ["V1"]},
                {"kind": "EventAtom", "name": "hard_brake", "args": ["V1"]},
            ]},
        }
        d2 = {
            "bindings": [{"name": "V1", "type": "Vehicle"}],
            "body": {"kind": "And", "items": [
                {"kind": "EventAtom", "name": "hard_brake", "args": ["V1"]},
                {"kind": "EventAtom", "name": "moving", "args": ["V1"]},
            ]},
        }
        assert dsl_equal(d1, d2)

    def test_different_predicates_not_equal(self):
        d1 = {
            "bindings": [{"name": "V1", "type": "Vehicle"}],
            "body": {"kind": "EventAtom", "name": "moving", "args": ["V1"]},
        }
        d2 = {
            "bindings": [{"name": "V1", "type": "Vehicle"}],
            "body": {"kind": "EventAtom", "name": "stop", "args": ["V1"]},
        }
        assert not dsl_equal(d1, d2)

    def test_missing_constraints_normalized(self):
        d1 = {
            "bindings": [{"name": "V1", "type": "Vehicle"}],
            "body": {"kind": "EventAtom", "name": "moving", "args": ["V1"]},
        }
        d2 = {
            "bindings": [{"name": "V1", "type": "Vehicle"}],
            "constraints": [],
            "body": {"kind": "EventAtom", "name": "moving", "args": ["V1"]},
        }
        assert dsl_equal(d1, d2)

    def test_empty_params_removed(self):
        d = {
            "bindings": [{"name": "V1", "type": "Vehicle"}],
            "body": {"kind": "EventAtom", "name": "moving", "args": ["V1"], "params": {}},
        }
        canon = canonicalize_dsl(d)
        assert "params" not in canon["body"]


# ---------------------------------------------------------------------------
# Parse metrics tests
# ---------------------------------------------------------------------------

class TestParseMetrics:
    def _gold(self):
        return {
            "bindings": [{"name": "V1", "type": "Vehicle"}],
            "body": {"kind": "EventAtom", "name": "hard_brake", "args": ["V1"]},
        }

    def test_exact_match(self):
        gold = self._gold()
        pred = self._gold()
        m = compute_parse_metrics(pred, gold)
        assert m["exact_match"] is True
        assert m["pred_arg_f1"] == 1.0

    def test_wrong_predicate(self):
        gold = self._gold()
        pred = {
            "bindings": [{"name": "V1", "type": "Vehicle"}],
            "body": {"kind": "EventAtom", "name": "moving", "args": ["V1"]},
        }
        m = compute_parse_metrics(pred, gold)
        assert m["exact_match"] is False
        assert m["pred_arg_f1"] == 0.0

    def test_parse_failure(self):
        gold = self._gold()
        m = compute_parse_metrics(None, gold, parse_success=False)
        assert m["exact_match"] is False
        assert m["pred_arg_f1"] == 0.0
        assert m["dsl_valid"] is False

    def test_structural_f1_partial(self):
        """And formula vs single atom: partial structural overlap."""
        gold = {
            "bindings": [{"name": "V1", "type": "Vehicle"}],
            "body": {"kind": "Until", "interval": [0, 30],
                     "left": {"kind": "EventAtom", "name": "moving", "args": ["V1"]},
                     "right": {"kind": "EventAtom", "name": "stop", "args": ["V1"]}},
        }
        pred = {
            "bindings": [{"name": "V1", "type": "Vehicle"}],
            "body": {"kind": "EventAtom", "name": "moving", "args": ["V1"]},
        }
        m = compute_parse_metrics(pred, gold)
        # pred has subset of gold's structural nodes
        assert m["structural_f1"] < 1.0

    def test_aggregate(self):
        metrics = [
            {"schema_valid": True, "dsl_valid": True, "exact_match": True,
             "structural_f1": 1.0, "pred_arg_f1": 1.0, "frame_accuracy": 1.0,
             "parse_success": True, "executable": True,
             "pred_arg_precision": 1.0, "pred_arg_recall": 1.0},
            {"schema_valid": True, "dsl_valid": False, "exact_match": False,
             "structural_f1": 0.0, "pred_arg_f1": 0.0, "frame_accuracy": 0.0,
             "parse_success": False, "executable": False,
             "pred_arg_precision": 0.0, "pred_arg_recall": 0.0},
        ]
        agg = aggregate_parse_metrics(metrics)
        assert agg["dsl_valid"] == 0.5
        assert agg["exact_match"] == 0.5

    def test_extract_atoms(self):
        d = {
            "body": {"kind": "And", "items": [
                {"kind": "EventAtom", "name": "moving", "args": ["V1"]},
                {"kind": "NumericAtom", "signal": "speed", "args": ["V1"], "op": ">", "value": 0.5},
            ]},
        }
        atoms = extract_atoms(d)
        assert len(atoms) == 2

    def test_extract_frame(self):
        d = {
            "bindings": [{"name": "V1", "type": "Vehicle"}],
            "body": {"kind": "Until", "interval": [0, 30],
                     "left": {"kind": "EventAtom", "name": "moving", "args": ["V1"]},
                     "right": {"kind": "EventAtom", "name": "stop", "args": ["V1"]}},
        }
        frame = extract_frame(d)
        assert "Vehicle" in frame["agent_types"]
        assert "moving" in frame["predicates"]
        assert "Until" in frame["temporal_ops"]


# ---------------------------------------------------------------------------
# Retrieval metrics tests
# ---------------------------------------------------------------------------

class TestRetrievalMetrics:
    def test_perfect_retrieval(self):
        results = [
            ExecutionResult(matched=True, scene_id="s1", score=1.0),
            ExecutionResult(matched=False, scene_id="s2"),
        ]
        m = compute_retrieval_metrics(results, {"s1"})
        assert m["precision"] == 1.0
        assert m["recall"] == 1.0
        assert m["f1"] == 1.0
        assert m["success"] is True

    def test_no_retrieval(self):
        results = [
            ExecutionResult(matched=False, scene_id="s1"),
        ]
        m = compute_retrieval_metrics(results, {"s1"})
        assert m["recall"] == 0.0
        assert m["success"] is False

    def test_overretrieval(self):
        results = [
            ExecutionResult(matched=True, scene_id=f"s{i}", score=0.5)
            for i in range(50)
        ]
        m = compute_retrieval_metrics(results, {"s0"})
        assert m["precision"] < 0.1
        assert m["recall"] == 1.0

    def test_recall_at_k(self):
        results = [
            ExecutionResult(matched=True, scene_id="s1", score=0.9),  # positive, rank 1
            ExecutionResult(matched=True, scene_id="s3", score=0.5),  # not positive
            ExecutionResult(matched=True, scene_id="s2", score=0.3),  # positive, rank 3
        ]
        m = compute_retrieval_metrics(results, {"s1", "s2"}, ks=(1, 5))
        assert m["recall_at_1"] == 0.5  # s1 in top-1
        assert m["recall_at_5"] == 1.0  # both s1, s2 in top-5

    def test_aggregate(self):
        per_query = [
            {"precision": 1.0, "recall": 1.0, "f1": 1.0, "success": True,
             "recall_at_1": 1.0, "recall_at_5": 1.0, "recall_at_10": 1.0, "ndcg_at_10": 1.0},
            {"precision": 0.0, "recall": 0.0, "f1": 0.0, "success": False,
             "recall_at_1": 0.0, "recall_at_5": 0.0, "recall_at_10": 0.0, "ndcg_at_10": 0.0},
        ]
        agg = aggregate_retrieval_metrics(per_query)
        assert agg["f1"] == 0.5


# ---------------------------------------------------------------------------
# Failure analysis tests
# ---------------------------------------------------------------------------

class TestFailureAnalysis:
    def test_classify_undeclared(self):
        cat = classify_parse_failure(["Undeclared variable 'X'"], [])
        assert cat == "undeclared_variable"

    def test_classify_unknown_predicate(self):
        cat = classify_parse_failure(["Unknown event macro: 'fly'"], [])
        assert cat == "unknown_predicate"

    def test_classify_abstained(self):
        cat = classify_parse_failure(["No predicate atoms extracted"], [])
        assert cat == "parser_abstained"

    def test_failure_summary(self):
        per_query = [
            {"parse_success": False, "parse_failure_category": "parser_abstained"},
            {"parse_success": False, "parse_failure_category": "parser_abstained"},
            {"parse_success": True, "retrieval_success": False, "retrieval_failure_category": "no_positive_retrieved"},
        ]
        counts = failure_summary(per_query)
        assert counts["parser_abstained"] == 2
        assert counts["no_positive_retrieved"] == 1


# ---------------------------------------------------------------------------
# Runtime metrics tests
# ---------------------------------------------------------------------------

class TestRuntimeMetrics:
    def test_stats(self):
        s = compute_runtime_stats([10, 20, 30, 40, 50])
        assert s["mean"] == 30.0
        assert s["median"] == 30.0
        assert s["min"] == 10
        assert s["max"] == 50

    def test_empty(self):
        s = compute_runtime_stats([])
        assert s["mean"] == 0


# ---------------------------------------------------------------------------
# Integration test: run eval on benchmark with rule parser
# ---------------------------------------------------------------------------
