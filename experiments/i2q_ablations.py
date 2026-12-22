"""Component ablations of Table 12, applied to a parsed query.

Each ablation removes one layer of the DSL from the front end's program before execution:

  no_types     every agent variable may bind an agent of any class
  no_map       map atoms and map macros become the always-true atom speed(x) >= -999
  no_pairwise  pairwise relations and pairwise signals become that atom
  no_temporal  Eventually / Always are replaced by their operand, Until by the conjunction of its operands
  no_macros    every event macro becomes that atom (the conditions the front end can only express
               through macros are lost, as for the map and pairwise layers)

Boolean-only matching and disabled ranking need no re-execution: they rank the full system's
matched set by a constant score (see make_tables.py).
"""
from __future__ import annotations

import copy
import dataclasses

from intent2query.dsl.ast import (Always, And, Eventually, EventAtom, Formula, MapAtom, Not, NumericAtom, Or,
                                  Query, RelationalAtom, Until)
from intent2query.dsl.ast import UNTYPED

ABLATIONS = ("no_types", "no_map", "no_pairwise", "no_temporal", "no_macros")

_MAP_MACROS = {"cross_from_sidewalk", "enter_crosswalk", "exit_crosswalk",
               "approach_stopbar", "leave_pedwait", "stop_at_stopbar", "yield_to"}
_PAIRWISE_PREDS = {"near", "approaching", "conflict_proximity", "ahead_of", "behind", "follow"}
_PAIRWISE_SIGNALS = {"distance", "closing_speed", "ttc"}


def _true_atom(args):
    return NumericAtom(signal="speed", args=args, op=">=", value=-999)


@dataclasses.dataclass
class _Cfg:
    use_map_predicates: bool = True
    use_pairwise_geometry: bool = True
    use_temporal_operators: bool = True


def _transform(f: Formula, cfg: _Cfg) -> Formula:
    if isinstance(f, EventAtom):
        if not cfg.use_map_predicates and f.name in _MAP_MACROS:
            return _true_atom(f.args[:1])
        return f
    if isinstance(f, MapAtom):
        return _true_atom(f.args[:1]) if not cfg.use_map_predicates else f
    if isinstance(f, RelationalAtom):
        if not cfg.use_pairwise_geometry and f.predicate in _PAIRWISE_PREDS:
            return _true_atom([f.args[0]])
        return f
    if isinstance(f, NumericAtom):
        if not cfg.use_pairwise_geometry and f.signal in _PAIRWISE_SIGNALS:
            return _true_atom([f.args[0]])
        return f
    if isinstance(f, Not):
        f.child = _transform(f.child, cfg)
        return f
    if isinstance(f, (And, Or)):
        f.items = [_transform(i, cfg) for i in f.items]
        return f
    if isinstance(f, (Eventually, Always)):
        if not cfg.use_temporal_operators:
            return _transform(f.child, cfg)
        f.child = _transform(f.child, cfg)
        return f
    if isinstance(f, Until):
        if not cfg.use_temporal_operators:
            return And(items=[_transform(f.left, cfg), _transform(f.right, cfg)])
        f.left = _transform(f.left, cfg)
        f.right = _transform(f.right, cfg)
        return f
    return f


def _drop_macros(f: Formula) -> Formula:
    if isinstance(f, EventAtom):
        return _true_atom(f.args[:1])
    for attr in ("child", "left", "right"):
        if hasattr(f, attr):
            setattr(f, attr, _drop_macros(getattr(f, attr)))
    if hasattr(f, "items"):
        f.items = [_drop_macros(x) for x in f.items]
    return f


def ablate(query: Query, ablation: str) -> Query:
    """Return a copy of ``query`` with one DSL layer removed."""
    if ablation == "no_types":
        return dataclasses.replace(query, bindings=[dataclasses.replace(b, agent_type=UNTYPED)
                                                    for b in query.bindings])
    q = copy.deepcopy(query)
    if ablation == "no_macros":
        q.body = _drop_macros(q.body)
        return q
    cfg = {"no_map": _Cfg(use_map_predicates=False),
           "no_pairwise": _Cfg(use_pairwise_geometry=False),
           "no_temporal": _Cfg(use_temporal_operators=False)}[ablation]
    q.body = _transform(q.body, cfg)
    return q
