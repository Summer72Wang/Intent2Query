"""DSL canonicalization for fair comparison.

Normalizes DSL representations so that semantically equivalent queries
compare as equal despite surface-level differences (variable naming,
commutative reordering, default values, etc.).
"""

from __future__ import annotations

import json
from typing import Any


def canonicalize_dsl(d: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize a DSL query dict for fair comparison.

    Normalizations applied:
    1. Sort And/Or children by canonical form (commutative)
    2. Normalize variable names via alpha-renaming
    3. Ensure constraints list is present (empty if none)
    4. Normalize interval representation [float, float]
    5. Remove empty params dicts
    """
    d = json.loads(json.dumps(d))  # deep copy

    # Ensure constraints present
    d.setdefault("constraints", [])

    # Alpha-rename variables
    d = _alpha_rename(d)

    # Normalize body
    if "body" in d:
        d["body"] = _canon_formula(d["body"])

    # Sort constraints
    d["constraints"] = sorted(
        d["constraints"],
        key=lambda c: (c.get("left", ""), c.get("right", "")),
    )

    return d


def _alpha_rename(d: dict[str, Any]) -> dict[str, Any]:
    """Rename variables to canonical form based on type and order.

    Vehicle -> v1, v2, ...; Pedestrian -> p1, p2, ...; Cyclist -> c1, c2, ...
    """
    bindings = d.get("bindings", [])
    counters = {"Vehicle": 0, "Pedestrian": 0, "Cyclist": 0}
    prefix = {"Vehicle": "v", "Pedestrian": "p", "Cyclist": "c"}
    rename_map: dict[str, str] = {}

    for b in bindings:
        agent_type = b.get("type", "Vehicle")
        counters[agent_type] = counters.get(agent_type, 0) + 1
        new_name = f"{prefix.get(agent_type, 'x')}{counters[agent_type]}"
        rename_map[b["name"]] = new_name
        b["name"] = new_name

    # Apply renaming to constraints
    for c in d.get("constraints", []):
        c["left"] = rename_map.get(c["left"], c["left"])
        c["right"] = rename_map.get(c["right"], c["right"])

    # Apply renaming to body
    if "body" in d:
        d["body"] = _rename_in_formula(d["body"], rename_map)

    return d


def _rename_in_formula(f: dict[str, Any], rename: dict[str, str]) -> dict[str, Any]:
    """Recursively rename variables in a formula."""
    kind = f.get("kind", "")
    if "args" in f:
        f["args"] = [rename.get(a, a) for a in f["args"]]
    if kind == "Not" and "child" in f:
        f["child"] = _rename_in_formula(f["child"], rename)
    elif kind in ("And", "Or") and "items" in f:
        f["items"] = [_rename_in_formula(i, rename) for i in f["items"]]
    elif kind in ("Eventually", "Always") and "child" in f:
        f["child"] = _rename_in_formula(f["child"], rename)
    elif kind == "Until":
        if "left" in f:
            f["left"] = _rename_in_formula(f["left"], rename)
        if "right" in f:
            f["right"] = _rename_in_formula(f["right"], rename)
    return f


def _canon_formula(f: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize a formula node recursively."""
    kind = f.get("kind", "")

    # Remove empty params
    if "params" in f and not f["params"]:
        del f["params"]

    # Normalize intervals
    if "interval" in f:
        f["interval"] = [float(f["interval"][0]), float(f["interval"][1])]

    # Recursively canonicalize children
    if kind == "Not" and "child" in f:
        f["child"] = _canon_formula(f["child"])
    elif kind in ("And", "Or") and "items" in f:
        f["items"] = [_canon_formula(i) for i in f["items"]]
        # Sort items for commutative operators
        f["items"] = sorted(f["items"], key=_formula_sort_key)
    elif kind in ("Eventually", "Always") and "child" in f:
        f["child"] = _canon_formula(f["child"])
    elif kind == "Until":
        if "left" in f:
            f["left"] = _canon_formula(f["left"])
        if "right" in f:
            f["right"] = _canon_formula(f["right"])

    return f


def _formula_sort_key(f: dict[str, Any]) -> str:
    """Stable sort key for formula nodes."""
    return json.dumps(f, sort_keys=True)


def dsl_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Check if two DSL dicts are equivalent after canonicalization."""
    ca = canonicalize_dsl(a)
    cb = canonicalize_dsl(b)
    return json.dumps(ca, sort_keys=True) == json.dumps(cb, sort_keys=True)
