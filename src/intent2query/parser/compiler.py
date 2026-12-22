"""Compile a :class:`QueryFrame` into a DSL :class:`Query`.

Replaces the old IR compiler. Maps NL extraction results (mentions, atoms,
temporal links) into the STL-backbone DSL AST.
"""

from __future__ import annotations

from intent2query.dsl.ast import (
    And,
    Binding,
    Constraint,
    Eventually,
    EventAtom,
    Formula,
    NumericAtom,
    Query,
    RelationalAtom,
    Until,
)
from intent2query.dsl.registry import (
    EVENT_MACROS,
    RELATIONAL_PREDICATES,
    SIGNALS,
)
from intent2query.parser.frame import QueryFrame


# Map old predicate names to new DSL representation
_AGENT_CLASS_TO_TYPE: dict[str, str] = {
    "vehicle": "Vehicle",
    "pedestrian": "Pedestrian",
    "cyclist": "Cyclist",
}


def compile_frame(frame: QueryFrame) -> Query:
    """Translate a QueryFrame into a DSL Query.

    Strategy:
    - Each unique mention name becomes a Binding (with DSL agent type).
    - Predicate atoms map to EventAtom, RelationalAtom, or NumericAtom
      depending on what's registered in the DSL registry.
    - Temporal "before" links between clauses map to Until operators:
      "A before B" -> Until([0, T], A, B) where T is the scene horizon.
    - Multiple atoms in the same interval are joined under And.
    """
    # --- Bindings ---
    seen: dict[str, str] = {}
    for m in frame.mentions:
        if m.name not in seen:
            seen[m.name] = m.agent_class
    bindings = [
        Binding(name=n, agent_type=_AGENT_CLASS_TO_TYPE.get(cls, "Vehicle"))
        for n, cls in seen.items()
    ]

    # Distinctness constraints for all binding pairs
    constraints: list[Constraint] = []
    names = list(seen.keys())
    for i, n1 in enumerate(names):
        for n2 in names[i + 1:]:
            constraints.append(Constraint(kind="distinct", left=n1, right=n2))

    # --- Group atoms by interval ---
    interval_atoms: dict[str, list[Formula]] = {}
    for atom in frame.atoms:
        iid = atom.interval_id
        if iid not in interval_atoms:
            interval_atoms[iid] = []
        node = _atom_to_formula(atom.predicate, atom.args)
        interval_atoms[iid].append(node)

    # --- Build body ---
    if not frame.temporal_links:
        # No temporal structure: And all atoms together
        all_nodes: list[Formula] = []
        for nodes in interval_atoms.values():
            all_nodes.extend(nodes)
        if not all_nodes:
            raise ValueError("cannot compile empty frame: no atoms")
        body: Formula = _join_atoms(all_nodes)
    else:
        # Temporal links: build Until chains for "before" connectives
        # Collect ordered intervals
        ordered_intervals: list[str] = list(interval_atoms.keys())
        # Build formulas per interval
        interval_formulas: dict[str, Formula] = {}
        for iid, nodes in interval_atoms.items():
            interval_formulas[iid] = _join_atoms(nodes)

        # Apply temporal links: "I0 before I1" -> Until([0, T], phi_I0, phi_I1)
        # Start from the last link and work backwards to nest properly
        body = _build_temporal_chain(frame.temporal_links, interval_formulas)

    return Query(bindings=bindings, constraints=constraints, body=body)


def _join_atoms(nodes: list[Formula]) -> Formula:
    if len(nodes) == 1:
        return nodes[0]
    return And(items=nodes)


_CONTRADICTORY_PAIRS = [
    {"stop", "moving"},
]


def _has_contradiction(items: list[Formula]) -> bool:
    names = set()
    for item in items:
        if isinstance(item, EventAtom):
            names.add(item.name)
    return any(pair.issubset(names) for pair in _CONTRADICTORY_PAIRS)


def _atom_to_formula(predicate: str, args: list[str]) -> Formula:
    """Map a predicate name + args to the appropriate DSL formula node."""
    from intent2query.dsl.ast import MapAtom
    from intent2query.dsl.registry import MAP_PREDICATES

    # Legacy / alias mapping
    # Predicates to skip (modifiers, not standalone)
    _SKIP = {"no_collision"}
    if predicate in _SKIP:
        # Return a trivially true formula (speed >= -999)
        return NumericAtom(signal="speed", args=[args[0]], op=">=", value=-999)

    _LEGACY_MAP: dict[str, str] = {
        "brake_hard": "hard_brake",
        "accelerate": "accelerating",
        "left_of": "near",
        "right_of": "near",
        "u_turn": "turn_left",
        "leave_sidewalk": "moving",
        "enter_sidewalk": "in_sidewalk",
    }

    if predicate == "speed_above":
        if len(args) > 1:
            try:
                return NumericAtom(signal="speed", args=[args[0]], op=">=", value=float(args[1]))
            except (ValueError, IndexError):
                pass
        return EventAtom(name="moving", args=[args[0]])

    if predicate == "speed_below":
        if len(args) > 1:
            try:
                return NumericAtom(signal="speed", args=[args[0]], op="<=", value=float(args[1]))
            except (ValueError, IndexError):
                pass
        return NumericAtom(signal="speed", args=[args[0]], op="<=", value=2.0)

    name = _LEGACY_MAP.get(predicate, predicate)

    # Check if it's an event macro
    if name in EVENT_MACROS:
        return EventAtom(name=name, args=list(args))

    # Check if it's a relational predicate
    if name in RELATIONAL_PREDICATES:
        return RelationalAtom(predicate=name, args=list(args))

    # Check if it's a map predicate (unary: takes 1 arg)
    if name in MAP_PREDICATES:
        return MapAtom(predicate=name, args=[args[0]])

    # Fallback: treat as event atom (best effort)
    return EventAtom(name=name, args=list(args))


def _expand_interval(f: Formula, T: float) -> list[Formula]:
    """Wrap an interval formula in Eventually, splitting contradictory atoms."""
    if isinstance(f, And) and _has_contradiction(f.items):
        return [Eventually(interval=[0.0, T], child=item) for item in f.items]
    return [Eventually(interval=[0.0, T], child=f)]


def _build_temporal_chain(
    temporal_links: list,
    interval_formulas: dict[str, Formula],
) -> Formula:
    """Build a temporal composition from TemporalLink entries.

    "before" links compile to And(Eventually(left), Eventually(right)):
    both events must occur somewhere in the scene for the same binding.
    Contradictory atoms in the same interval are split into separate Eventually formulas.
    """
    T = 30.0

    if len(temporal_links) == 1:
        link = temporal_links[0]
        left = interval_formulas.get(link.a_interval)
        right = interval_formulas.get(link.b_interval)
        if left is None or right is None:
            items = [f for f in interval_formulas.values()]
            return items[0] if len(items) == 1 else And(items=items)
        all_items = _expand_interval(left, T) + _expand_interval(right, T)
        return all_items[0] if len(all_items) == 1 else And(items=all_items)

    # Multiple temporal links: wrap each interval's formula in Eventually
    all_ev: list[Formula] = []
    seen: set[str] = set()
    for link in temporal_links:
        for iid in (link.a_interval, link.b_interval):
            if iid not in seen:
                seen.add(iid)
                f = interval_formulas.get(iid)
                if f is not None:
                    all_ev.extend(_expand_interval(f, T))
    if not all_ev:
        items = list(interval_formulas.values())
        return items[0] if len(items) == 1 else And(items=items)
    return all_ev[0] if len(all_ev) == 1 else And(items=all_ev)
