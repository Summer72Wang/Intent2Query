"""JSON extraction and normalization for LLM-emitted DSL queries.

Handles common LLM formatting quirks: markdown fences, casing issues,
agent type aliases, missing fields.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

# Regex to extract JSON from markdown fenced blocks or raw text.
_JSON_BLOCK = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL)
_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> Optional[dict[str, Any]]:
    """Extract the first JSON object from an LLM response string."""
    m = _JSON_BLOCK.search(text)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    m = _JSON_OBJECT.search(text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return None


# ----- Normalization --------------------------------------------------------

_AGENT_TYPE_ALIASES: dict[str, str] = {
    # LLMs may emit lowercase or legacy names
    "vehicle": "Vehicle",
    "pedestrian": "Pedestrian",
    "cyclist": "Cyclist",
    "car": "Vehicle",
    "truck": "Vehicle",
    "bus": "Vehicle",
    "van": "Vehicle",
    "sedan": "Vehicle",
    "suv": "Vehicle",
    "person": "Pedestrian",
    "walker": "Pedestrian",
    "bicycle": "Cyclist",
    "bike": "Cyclist",
    "biker": "Cyclist",
}

_KIND_ALIASES: dict[str, str] = {
    "numericatom": "NumericAtom",
    "numeric_atom": "NumericAtom",
    "relationalatom": "RelationalAtom",
    "relational_atom": "RelationalAtom",
    "mapatom": "MapAtom",
    "map_atom": "MapAtom",
    "eventatom": "EventAtom",
    "event_atom": "EventAtom",
    "not": "Not",
    "and": "And",
    "or": "Or",
    "eventually": "Eventually",
    "always": "Always",
    "until": "Until",
}


def normalize_query_dict(d: dict[str, Any]) -> dict[str, Any]:
    """Apply lenient fixes to common LLM formatting issues on a DSL query dict."""
    d = json.loads(json.dumps(d))  # deep copy

    # Normalize bindings
    for b in d.get("bindings", []):
        t = b.get("type", "")
        b["type"] = _AGENT_TYPE_ALIASES.get(t.lower(), t) if t else "Vehicle"

    # Normalize constraints
    for c in d.get("constraints", []):
        c.setdefault("kind", "distinct")

    # Normalize body recursively
    if "body" in d:
        d["body"] = _normalize_formula(d["body"])

    return d


def _normalize_formula(e: dict[str, Any]) -> dict[str, Any]:
    """Recursively normalize a formula node."""
    kind = e.get("kind", "")
    # Fix kind casing
    normalized_kind = _KIND_ALIASES.get(kind.lower(), kind)
    e["kind"] = normalized_kind
    kind = normalized_kind

    if kind == "NumericAtom":
        e.setdefault("args", [])
        e.setdefault("op", ">")
        e.setdefault("value", 0)
        return e

    if kind in ("RelationalAtom", "MapAtom"):
        e.setdefault("args", [])
        e.setdefault("params", {})
        # Lowercase predicate names
        if "predicate" in e:
            e["predicate"] = e["predicate"].lower().replace("-", "_").replace(" ", "_")
        return e

    if kind == "EventAtom":
        e.setdefault("args", [])
        e.setdefault("params", {})
        if "name" in e:
            e["name"] = e["name"].lower().replace("-", "_").replace(" ", "_")
        return e

    if kind == "Not":
        if "child" in e:
            e["child"] = _normalize_formula(e["child"])
        # Handle LLM using "expr" instead of "child"
        elif "expr" in e:
            e["child"] = _normalize_formula(e.pop("expr"))
        return e

    if kind in ("And", "Or"):
        e["items"] = [_normalize_formula(s) for s in e.get("items", [])]
        return e

    if kind in ("Eventually", "Always"):
        e.setdefault("interval", [0.0, 30.0])
        if "child" in e:
            e["child"] = _normalize_formula(e["child"])
        return e

    if kind == "Until":
        e.setdefault("interval", [0.0, 30.0])
        if "left" in e:
            e["left"] = _normalize_formula(e["left"])
        if "right" in e:
            e["right"] = _normalize_formula(e["right"])
        return e

    # Inference: if no kind, try to infer
    if "signal" in e and "args" in e:
        e["kind"] = "NumericAtom"
        return _normalize_formula(e)
    if "name" in e and "args" in e:
        e["kind"] = "EventAtom"
        return _normalize_formula(e)
    if "predicate" in e and "args" in e:
        e["kind"] = "RelationalAtom"
        return _normalize_formula(e)
    if "items" in e:
        e["kind"] = "And"
        return _normalize_formula(e)

    return e
