"""JSON serialization / deserialization for the DSL AST.

Supports robust round-trip: Query <-> dict <-> JSON string.
"""

from __future__ import annotations

import json
from typing import Any

from intent2query.dsl.ast import (
    COMPARATORS,
    FORMULA_KINDS,
    Always,
    And,
    Binding,
    Constraint,
    Eventually,
    EventAtom,
    Formula,
    MapAtom,
    Not,
    NumericAtom,
    Or,
    Query,
    RelationalAtom,
    Until,
)


# ---------------------------------------------------------------------------
# Serialization: AST -> dict -> JSON
# ---------------------------------------------------------------------------

def _formula_to_dict(node: Formula) -> dict[str, Any]:
    """Recursively serialize a formula node to a JSON-compatible dict."""
    if isinstance(node, NumericAtom):
        return {
            "kind": "NumericAtom",
            "signal": node.signal,
            "args": node.args,
            "op": node.op,
            "value": node.value,
        }
    if isinstance(node, RelationalAtom):
        d: dict[str, Any] = {
            "kind": "RelationalAtom",
            "predicate": node.predicate,
            "args": node.args,
        }
        if node.params:
            d["params"] = node.params
        return d
    if isinstance(node, MapAtom):
        d = {
            "kind": "MapAtom",
            "predicate": node.predicate,
            "args": node.args,
        }
        if node.params:
            d["params"] = node.params
        return d
    if isinstance(node, EventAtom):
        d = {
            "kind": "EventAtom",
            "name": node.name,
            "args": node.args,
        }
        if node.params:
            d["params"] = node.params
        return d
    if isinstance(node, Not):
        return {"kind": "Not", "child": _formula_to_dict(node.child)}
    if isinstance(node, And):
        return {"kind": "And", "items": [_formula_to_dict(i) for i in node.items]}
    if isinstance(node, Or):
        return {"kind": "Or", "items": [_formula_to_dict(i) for i in node.items]}
    if isinstance(node, Eventually):
        return {
            "kind": "Eventually",
            "interval": node.interval,
            "child": _formula_to_dict(node.child),
        }
    if isinstance(node, Always):
        return {
            "kind": "Always",
            "interval": node.interval,
            "child": _formula_to_dict(node.child),
        }
    if isinstance(node, Until):
        return {
            "kind": "Until",
            "interval": node.interval,
            "left": _formula_to_dict(node.left),
            "right": _formula_to_dict(node.right),
        }
    raise TypeError(f"Unknown formula node type: {type(node)}")


def to_dict(query: Query) -> dict[str, Any]:
    """Serialize a Query AST to a JSON-compatible dict."""
    d: dict[str, Any] = {
        "bindings": [
            {"name": b.name, "type": b.agent_type}
            for b in query.bindings
        ],
    }
    if query.constraints:
        d["constraints"] = [
            {"kind": c.kind, "left": c.left, "right": c.right}
            for c in query.constraints
        ]
    d["body"] = _formula_to_dict(query.body)
    return d


def to_json(query: Query, indent: int = 2) -> str:
    """Serialize a Query AST to a JSON string."""
    return json.dumps(to_dict(query), indent=indent)


# ---------------------------------------------------------------------------
# Deserialization: JSON -> dict -> AST
# ---------------------------------------------------------------------------

def _formula_from_dict(d: dict[str, Any]) -> Formula:
    """Recursively deserialize a formula node from a dict."""
    kind = d.get("kind")
    if kind is None:
        raise ValueError(f"Formula node missing 'kind': {d}")
    if kind not in FORMULA_KINDS:
        raise ValueError(f"Unknown formula kind: {kind!r}")

    if kind == "NumericAtom":
        op = d["op"]
        if op not in COMPARATORS:
            raise ValueError(f"Invalid comparator: {op!r}")
        return NumericAtom(
            signal=d["signal"],
            args=list(d.get("args", [])),
            op=op,
            value=float(d["value"]),
        )
    if kind == "RelationalAtom":
        return RelationalAtom(
            predicate=d["predicate"],
            args=list(d.get("args", [])),
            params=dict(d.get("params", {})),
        )
    if kind == "MapAtom":
        return MapAtom(
            predicate=d["predicate"],
            args=list(d.get("args", [])),
            params=dict(d.get("params", {})),
        )
    if kind == "EventAtom":
        return EventAtom(
            name=d["name"],
            args=list(d.get("args", [])),
            params=dict(d.get("params", {})),
        )
    if kind == "Not":
        return Not(child=_formula_from_dict(d["child"]))
    if kind == "And":
        return And(items=[_formula_from_dict(i) for i in d["items"]])
    if kind == "Or":
        return Or(items=[_formula_from_dict(i) for i in d["items"]])
    if kind == "Eventually":
        return Eventually(
            interval=list(d["interval"]),
            child=_formula_from_dict(d["child"]),
        )
    if kind == "Always":
        return Always(
            interval=list(d["interval"]),
            child=_formula_from_dict(d["child"]),
        )
    if kind == "Until":
        return Until(
            interval=list(d["interval"]),
            left=_formula_from_dict(d["left"]),
            right=_formula_from_dict(d["right"]),
        )
    raise ValueError(f"Unhandled formula kind: {kind!r}")  # pragma: no cover


def from_dict(d: dict[str, Any]) -> Query:
    """Deserialize a Query from a dict."""
    bindings = [
        Binding(name=b["name"], agent_type=b["type"])
        for b in d.get("bindings", [])
    ]
    constraints = [
        Constraint(kind=c["kind"], left=c["left"], right=c["right"])
        for c in d.get("constraints", [])
    ]
    body = _formula_from_dict(d["body"])
    return Query(bindings=bindings, constraints=constraints, body=body)


def from_json(text: str) -> Query:
    """Deserialize a Query from a JSON string."""
    return from_dict(json.loads(text))
