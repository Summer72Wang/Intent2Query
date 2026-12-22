"""Compile a :class:`QueryFrame` into a DSL :class:`Query`.

Replaces the old IR compiler. Maps NL extraction results (mentions, atoms,
temporal links) into the STL-backbone DSL AST.
"""

from __future__ import annotations

from intent2query.dsl.ast import (
    And,
    Binding,
    Constraint,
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
        # No temporal structure: just And all atoms together
        all_nodes: list[Formula] = []
        for nodes in interval_atoms.values():
            all_nodes.extend(nodes)
        if not all_nodes:
            raise ValueError("cannot compile empty frame: no atoms")
        body: Formula = all_nodes[0] if len(all_nodes) == 1 else And(items=all_nodes)
    else:
        # Temporal links: build Until chains for "before" connectives
        # Collect ordered intervals
        ordered_intervals: list[str] = list(interval_atoms.keys())
        # Build formulas per interval
        interval_formulas: dict[str, Formula] = {}
        for iid, nodes in interval_atoms.items():
            interval_formulas[iid] = nodes[0] if len(nodes) == 1 else And(items=nodes)

        # Apply temporal links: "I0 before I1" -> Until([0, T], phi_I0, phi_I1)
        # Start from the last link and work backwards to nest properly
        body = _build_temporal_chain(frame.temporal_links, interval_formulas)

    return Query(bindings=bindings, constraints=constraints, body=body)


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
        "left_of": "near",  # approximate: no left_of in DSL, use near
    }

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


def _build_temporal_chain(
    temporal_links: list,
    interval_formulas: dict[str, Formula],
) -> Formula:
    """Build a temporal composition from TemporalLink entries.

    "before" links map to Until: phi_left Until[0, 30] phi_right
    This represents "phi_left holds until phi_right becomes true".
    """
    # Default scene horizon for temporal intervals
    T = 30.0

    # Build a graph: a_interval -> (b_interval, kind)
    # Then chain them
    if len(temporal_links) == 1:
        link = temporal_links[0]
        left = interval_formulas.get(link.a_interval)
        right = interval_formulas.get(link.b_interval)
        if left is None or right is None:
            # Fallback: return whatever we have
            items = [f for f in interval_formulas.values()]
            return items[0] if len(items) == 1 else And(items=items)
        return Until(interval=[0.0, T], left=left, right=right)

    # Multiple temporal links: chain them
    # For simplicity, build nested Until from left to right
    # link[0]: I0 before I1, link[1]: I1 before I2
    # -> Until(I0, Until(I1, I2))
    result: Formula | None = None
    for link in reversed(temporal_links):
        right = interval_formulas.get(link.b_interval)
        if result is None:
            left = interval_formulas.get(link.a_interval)
            if left is not None and right is not None:
                result = Until(interval=[0.0, T], left=left, right=right)
            elif right is not None:
                result = right
        else:
            left = interval_formulas.get(link.a_interval)
            if left is not None:
                result = Until(interval=[0.0, T], left=left, right=result)

    if result is None:
        items = list(interval_formulas.values())
        return items[0] if len(items) == 1 else And(items=items)
    return result
