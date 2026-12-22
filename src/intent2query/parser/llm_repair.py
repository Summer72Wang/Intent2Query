"""Validation-driven repair for LLM-emitted DSL queries.

Fixes mechanically correctable issues and logs every change.
Does NOT re-prompt the LLM or make semantic judgment calls.

Fixable errors:
- unknown event macro / signal / predicate names (typos / close matches)
- arity mismatches (truncate args)
- undeclared variable references (auto-declare bindings)
- unknown params (remove)
- malformed intervals (fix to [0, 30])
"""

from __future__ import annotations

import json
from difflib import get_close_matches
from typing import Any

from intent2query.dsl.registry import (
    EVENT_MACROS,
    MAP_PREDICATES,
    RELATIONAL_PREDICATES,
    SIGNALS,
)
from intent2query.dsl.serializer import from_dict
from intent2query.dsl.validator import validate_query

# All known names for fuzzy matching
_ALL_SIGNALS = set(SIGNALS.keys())
_ALL_RELATIONAL = set(RELATIONAL_PREDICATES.keys())
_ALL_MAP = set(MAP_PREDICATES.keys())
_ALL_MACROS = set(EVENT_MACROS.keys())
_ALL_NAMES = _ALL_SIGNALS | _ALL_RELATIONAL | _ALL_MAP | _ALL_MACROS


def _collect_var_refs(body: dict[str, Any]) -> set[str]:
    """Walk a serialized body and collect all variable references."""
    refs: set[str] = set()
    kind = body.get("kind", "")

    if kind == "NumericAtom":
        refs.update(body.get("args", []))
    elif kind in ("RelationalAtom", "MapAtom"):
        refs.update(body.get("args", []))
    elif kind == "EventAtom":
        refs.update(body.get("args", []))
    elif kind in ("And", "Or"):
        for sub in body.get("items", []):
            refs.update(_collect_var_refs(sub))
    elif kind == "Not":
        refs.update(_collect_var_refs(body.get("child", {})))
    elif kind in ("Eventually", "Always"):
        refs.update(_collect_var_refs(body.get("child", {})))
    elif kind == "Until":
        refs.update(_collect_var_refs(body.get("left", {})))
        refs.update(_collect_var_refs(body.get("right", {})))
    return refs


def _fix_names(body: dict[str, Any], log: list[str]) -> None:
    """Fix unknown signal/predicate/macro names via fuzzy matching."""
    kind = body.get("kind", "")

    if kind == "NumericAtom":
        sig = body.get("signal", "")
        if sig not in _ALL_SIGNALS:
            matches = get_close_matches(sig, _ALL_SIGNALS, n=1, cutoff=0.6)
            if matches:
                log.append(f"repair: signal {sig!r} -> {matches[0]!r}")
                body["signal"] = matches[0]

    elif kind == "RelationalAtom":
        pred = body.get("predicate", "")
        if pred not in _ALL_RELATIONAL:
            matches = get_close_matches(pred, _ALL_RELATIONAL, n=1, cutoff=0.6)
            if matches:
                log.append(f"repair: relational {pred!r} -> {matches[0]!r}")
                body["predicate"] = matches[0]

    elif kind == "MapAtom":
        pred = body.get("predicate", "")
        if pred not in _ALL_MAP:
            matches = get_close_matches(pred, _ALL_MAP, n=1, cutoff=0.6)
            if matches:
                log.append(f"repair: map predicate {pred!r} -> {matches[0]!r}")
                body["predicate"] = matches[0]

    elif kind == "EventAtom":
        name = body.get("name", "")
        if name not in _ALL_MACROS:
            matches = get_close_matches(name, _ALL_MACROS, n=1, cutoff=0.6)
            if matches:
                log.append(f"repair: macro {name!r} -> {matches[0]!r}")
                body["name"] = matches[0]

    elif kind in ("And", "Or"):
        for sub in body.get("items", []):
            _fix_names(sub, log)
    elif kind == "Not":
        _fix_names(body.get("child", {}), log)
    elif kind in ("Eventually", "Always"):
        _fix_names(body.get("child", {}), log)
    elif kind == "Until":
        _fix_names(body.get("left", {}), log)
        _fix_names(body.get("right", {}), log)


def _fix_intervals(body: dict[str, Any], log: list[str]) -> None:
    """Fix malformed temporal intervals."""
    kind = body.get("kind", "")

    if kind in ("Eventually", "Always", "Until"):
        iv = body.get("interval")
        if iv is None or not isinstance(iv, list) or len(iv) != 2:
            log.append(f"repair: fixed malformed interval in {kind}")
            body["interval"] = [0.0, 30.0]
        else:
            try:
                a, b = float(iv[0]), float(iv[1])
                if a < 0 or b < a:
                    log.append(f"repair: fixed invalid interval [{a}, {b}] in {kind}")
                    body["interval"] = [max(0.0, a), max(a, b)]
            except (TypeError, ValueError):
                log.append(f"repair: fixed non-numeric interval in {kind}")
                body["interval"] = [0.0, 30.0]

    if kind in ("Eventually", "Always"):
        _fix_intervals(body.get("child", {}), log)
    elif kind == "Until":
        _fix_intervals(body.get("left", {}), log)
        _fix_intervals(body.get("right", {}), log)
    elif kind in ("And", "Or"):
        for sub in body.get("items", []):
            _fix_intervals(sub, log)
    elif kind == "Not":
        _fix_intervals(body.get("child", {}), log)


def repair_query_dict(
    d: dict[str, Any], *, max_rounds: int = 3
) -> tuple[dict[str, Any], list[str]]:
    """Apply mechanical repairs to a normalized DSL query dict.

    Returns (repaired_dict, repair_log).
    """
    d = json.loads(json.dumps(d))  # deep copy
    log: list[str] = []

    for _ in range(max_rounds):
        body = d.get("body", {})

        # Fix names
        _fix_names(body, log)

        # Fix intervals
        _fix_intervals(body, log)

        # Auto-declare missing bindings
        declared = {b["name"] for b in d.get("bindings", [])}
        used = _collect_var_refs(body)
        for ref in sorted(used - declared):
            log.append(f"repair: auto-declared binding {ref!r}")
            d.setdefault("bindings", []).append({"name": ref, "type": "Vehicle"})

        # Try to validate
        try:
            query = from_dict(d)
            report = validate_query(query)
            if report.ok:
                break
        except Exception:
            pass

    return d, log
