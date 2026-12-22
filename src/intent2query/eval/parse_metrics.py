"""Parsing metrics for NL -> DSL evaluation.

Measures schema validity, DSL validity, exact match, structural F1,
predicate-argument precision/recall/F1, and semantic frame accuracy.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from intent2query.dsl.serializer import from_dict, to_dict
from intent2query.dsl.validator import validate_query
from intent2query.eval.canonicalize import canonicalize_dsl, dsl_equal


# ---------------------------------------------------------------------------
# Atom extraction from DSL for predicate-argument comparison
# ---------------------------------------------------------------------------

def extract_atoms(d: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract all semantic atoms from a DSL formula for comparison.

    An atom is: {kind, name_or_signal, args, op?, value?, predicate?}
    """
    body = d.get("body", {})
    atoms: list[dict[str, Any]] = []
    _walk_atoms(body, atoms)
    return atoms


def _walk_atoms(f: dict[str, Any], out: list[dict[str, Any]]) -> None:
    kind = f.get("kind", "")
    if kind == "NumericAtom":
        out.append({
            "kind": kind,
            "signal": f.get("signal"),
            "args": tuple(f.get("args", [])),
            "op": f.get("op"),
            "value": f.get("value"),
        })
    elif kind == "RelationalAtom":
        out.append({
            "kind": kind,
            "predicate": f.get("predicate"),
            "args": tuple(f.get("args", [])),
        })
    elif kind == "MapAtom":
        out.append({
            "kind": kind,
            "predicate": f.get("predicate"),
            "args": tuple(f.get("args", [])),
        })
    elif kind == "EventAtom":
        out.append({
            "kind": kind,
            "name": f.get("name"),
            "args": tuple(f.get("args", [])),
        })
    elif kind == "Not" and "child" in f:
        _walk_atoms(f["child"], out)
    elif kind in ("And", "Or"):
        for item in f.get("items", []):
            _walk_atoms(item, out)
    elif kind in ("Eventually", "Always") and "child" in f:
        _walk_atoms(f["child"], out)
    elif kind == "Until":
        if "left" in f:
            _walk_atoms(f["left"], out)
        if "right" in f:
            _walk_atoms(f["right"], out)


def _atom_key(atom: dict[str, Any]) -> str:
    """Stable key for atom comparison."""
    return json.dumps(atom, sort_keys=True, default=str)


# ---------------------------------------------------------------------------
# Structural node extraction for structural F1
# ---------------------------------------------------------------------------

def extract_structure(d: dict[str, Any]) -> list[str]:
    """Extract labeled structure nodes from DSL body for structural F1."""
    body = d.get("body", {})
    nodes: list[str] = []
    _walk_structure(body, nodes, depth=0)
    return nodes


def _walk_structure(f: dict[str, Any], out: list[str], depth: int) -> None:
    kind = f.get("kind", "")
    out.append(f"d{depth}:{kind}")
    if kind == "Not" and "child" in f:
        _walk_structure(f["child"], out, depth + 1)
    elif kind in ("And", "Or"):
        for item in f.get("items", []):
            _walk_structure(item, out, depth + 1)
    elif kind in ("Eventually", "Always") and "child" in f:
        out.append(f"d{depth}:interval={f.get('interval')}")
        _walk_structure(f["child"], out, depth + 1)
    elif kind == "Until":
        out.append(f"d{depth}:interval={f.get('interval')}")
        if "left" in f:
            _walk_structure(f["left"], out, depth + 1)
        if "right" in f:
            _walk_structure(f["right"], out, depth + 1)


# ---------------------------------------------------------------------------
# Semantic frame extraction
# ---------------------------------------------------------------------------

def extract_frame(d: dict[str, Any]) -> dict[str, Any]:
    """Extract a semantic frame from DSL for frame accuracy."""
    bindings = d.get("bindings", [])
    agent_types = set()
    for b in bindings:
        agent_types.add(b.get("type", ""))

    atoms = extract_atoms(d)
    predicates = set()
    for a in atoms:
        predicates.add(a.get("name") or a.get("predicate") or a.get("signal") or "")

    body = d.get("body", {})
    temporal_ops = set()
    _collect_temporal(body, temporal_ops)

    has_map = any(a["kind"] == "MapAtom" for a in atoms) or any(
        a["kind"] == "EventAtom" and a.get("name", "").startswith(("cross_", "enter_", "exit_", "approach_", "leave_", "stop_at", "yield_"))
        for a in atoms
    )

    return {
        "agent_types": agent_types,
        "predicates": predicates,
        "temporal_ops": temporal_ops,
        "has_map": has_map,
        "num_atoms": len(atoms),
    }


def _collect_temporal(f: dict[str, Any], ops: set[str]) -> None:
    kind = f.get("kind", "")
    if kind in ("Eventually", "Always", "Until"):
        ops.add(kind)
    if kind == "Not" and "child" in f:
        _collect_temporal(f["child"], ops)
    elif kind in ("And", "Or"):
        for item in f.get("items", []):
            _collect_temporal(item, ops)
    elif kind in ("Eventually", "Always") and "child" in f:
        _collect_temporal(f["child"], ops)
    elif kind == "Until":
        _collect_temporal(f.get("left", {}), ops)
        _collect_temporal(f.get("right", {}), ops)


# ---------------------------------------------------------------------------
# Metric computations
# ---------------------------------------------------------------------------

def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def compute_parse_metrics(
    predicted_dsl: Optional[dict[str, Any]],
    gold_dsl: dict[str, Any],
    parse_success: bool = True,
    schema_valid: bool = True,
) -> dict[str, Any]:
    """Compute all parsing metrics for one example.

    Args:
        predicted_dsl: The predicted DSL dict (None if parse failed).
        gold_dsl: The gold DSL dict.
        parse_success: Whether parsing succeeded at all.
        schema_valid: Whether the raw output was schema-valid.
    """
    metrics: dict[str, Any] = {
        "schema_valid": schema_valid,
        "parse_success": parse_success,
    }

    if predicted_dsl is None:
        metrics.update({
            "dsl_valid": False,
            "executable": False,
            "exact_match": False,
            "structural_f1": 0.0,
            "pred_arg_precision": 0.0,
            "pred_arg_recall": 0.0,
            "pred_arg_f1": 0.0,
            "frame_accuracy": 0.0,
        })
        return metrics

    # DSL validation
    try:
        query = from_dict(predicted_dsl)
        report = validate_query(query)
        metrics["dsl_valid"] = report.ok
        metrics["executable"] = report.ok
    except Exception:
        metrics["dsl_valid"] = False
        metrics["executable"] = False

    # Exact match after canonicalization
    metrics["exact_match"] = dsl_equal(predicted_dsl, gold_dsl)

    # Structural F1
    pred_struct = set(extract_structure(predicted_dsl))
    gold_struct = set(extract_structure(gold_dsl))
    tp = len(pred_struct & gold_struct)
    fp = len(pred_struct - gold_struct)
    fn = len(gold_struct - pred_struct)
    _, _, metrics["structural_f1"] = _prf(tp, fp, fn)

    # Predicate-argument F1
    pred_atoms = {_atom_key(a) for a in extract_atoms(predicted_dsl)}
    gold_atoms = {_atom_key(a) for a in extract_atoms(gold_dsl)}
    tp = len(pred_atoms & gold_atoms)
    fp = len(pred_atoms - gold_atoms)
    fn = len(gold_atoms - pred_atoms)
    p, r, f = _prf(tp, fp, fn)
    metrics["pred_arg_precision"] = p
    metrics["pred_arg_recall"] = r
    metrics["pred_arg_f1"] = f

    # Semantic frame accuracy
    pred_frame = extract_frame(predicted_dsl)
    gold_frame = extract_frame(gold_dsl)
    frame_matches = 0
    frame_total = 3  # agent_types, predicates, temporal_ops
    if pred_frame["agent_types"] == gold_frame["agent_types"]:
        frame_matches += 1
    if pred_frame["predicates"] == gold_frame["predicates"]:
        frame_matches += 1
    if pred_frame["temporal_ops"] == gold_frame["temporal_ops"]:
        frame_matches += 1
    metrics["frame_accuracy"] = frame_matches / frame_total

    return metrics


def aggregate_parse_metrics(per_query: list[dict[str, Any]]) -> dict[str, float]:
    """Macro-average parse metrics across queries."""
    if not per_query:
        return {}
    keys = [
        "schema_valid", "parse_success", "dsl_valid", "executable",
        "exact_match", "structural_f1", "pred_arg_precision",
        "pred_arg_recall", "pred_arg_f1", "frame_accuracy",
    ]
    agg = {}
    n = len(per_query)
    for k in keys:
        vals = [q.get(k, 0) for q in per_query]
        agg[k] = sum(float(v) for v in vals) / n
    return agg
