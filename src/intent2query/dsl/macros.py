"""Event macro expansion: named macros -> lower-level DSL formulas.

Design choice: LAZY expansion during evaluation (not eager during parsing).
Macros are kept as EventAtom nodes in the AST for readability and validation.
The evaluator expands them on the fly using this module's expand() function.

This keeps the AST compact and human-readable while allowing full STL
robustness computation through the expanded formulas.
"""

from __future__ import annotations

from typing import Any

from intent2query.dsl.ast import (
    Always,
    And,
    Eventually,
    EventAtom,
    Formula,
    MapAtom,
    Not,
    NumericAtom,
    Until,
)
from intent2query.dsl.registry import EVENT_MACROS


# Default scene horizon for temporal operators (seconds).
# This is the upper bound of [0, T] intervals when expanding macros.
# The actual scene duration may be shorter; the evaluator clips to scene bounds.
DEFAULT_HORIZON: float = 30.0


def expand(node: EventAtom, horizon: float = DEFAULT_HORIZON) -> Formula:
    """Expand an EventAtom into its lower-level formula.

    Args:
        node: The event macro invocation to expand.
        horizon: Scene time horizon T for bounded temporal intervals.

    Returns:
        The expanded Formula subtree.

    Raises:
        ValueError: If the macro name is unknown.
    """
    spec = EVENT_MACROS.get(node.name)
    if spec is None:
        raise ValueError(f"Unknown event macro: '{node.name}'")

    # Resolve parameters: user overrides on top of defaults
    params = _resolve_params(node)

    name = node.name
    args = node.args
    T = horizon

    # --- Unary motion macros ---
    if name == "moving":
        return NumericAtom(signal="speed", args=[args[0]], op=">", value=params["speed_thresh"])

    if name == "stop":
        return NumericAtom(signal="speed", args=[args[0]], op="<=", value=params["speed_thresh"])

    if name == "decelerating":
        return NumericAtom(signal="accel", args=[args[0]], op="<", value=params["accel_thresh"])

    if name == "hard_brake":
        return NumericAtom(signal="accel", args=[args[0]], op="<=", value=params["accel_thresh"])

    if name == "accelerating":
        return NumericAtom(signal="accel", args=[args[0]], op=">=", value=params["accel_thresh"])

    if name == "turn_left":
        return Eventually(
            interval=[0.0, T],
            child=NumericAtom(
                signal="yaw_rate", args=[args[0]], op=">=", value=params["yaw_thresh"]
            ),
        )

    if name == "turn_right":
        return Eventually(
            interval=[0.0, T],
            child=NumericAtom(
                signal="yaw_rate", args=[args[0]], op="<=", value=params["yaw_thresh"]
            ),
        )

    # --- Pairwise macros ---
    if name == "near_miss":
        return Eventually(
            interval=[0.0, T],
            child=And(items=[
                NumericAtom(signal="distance", args=[args[0], args[1]],
                            op="<=", value=params["distance_m"]),
                NumericAtom(signal="ttc", args=[args[0], args[1]],
                            op="<=", value=params["ttc_s"]),
            ]),
        )

    if name == "follow_geom":
        return Always(
            interval=[0.0, T],
            child=And(items=[
                NumericAtom(signal="distance", args=[args[0], args[1]],
                            op="<=", value=params["max_distance_m"]),
                NumericAtom(signal="closing_speed", args=[args[0], args[1]],
                            op=">=", value=params["closing_thresh"]),
            ]),
        )

    # --- Map-aware macros ---
    if name == "cross_from_sidewalk":
        return Until(
            interval=[0.0, T],
            left=MapAtom(predicate="in_sidewalk", args=[args[0]]),
            right=MapAtom(predicate="in_crosswalk", args=[args[0]]),
        )

    if name == "enter_crosswalk":
        return Until(
            interval=[0.0, T],
            left=Not(child=MapAtom(predicate="in_crosswalk", args=[args[0]])),
            right=MapAtom(predicate="in_crosswalk", args=[args[0]]),
        )

    if name == "exit_crosswalk":
        return Until(
            interval=[0.0, T],
            left=MapAtom(predicate="in_crosswalk", args=[args[0]]),
            right=Not(child=MapAtom(predicate="in_crosswalk", args=[args[0]])),
        )

    if name == "approach_stopbar":
        return Eventually(
            interval=[0.0, T],
            child=And(items=[
                MapAtom(predicate="on_stopbar", args=[args[0]]),
                NumericAtom(signal="speed", args=[args[0]], op=">", value=0.5),
            ]),
        )

    if name == "leave_pedwait":
        return Until(
            interval=[0.0, T],
            left=MapAtom(predicate="in_pedwait", args=[args[0]]),
            right=Not(child=MapAtom(predicate="in_pedwait", args=[args[0]])),
        )

    if name == "stop_at_stopbar":
        return Eventually(
            interval=[0.0, T],
            child=And(items=[
                MapAtom(predicate="on_stopbar", args=[args[0]]),
                NumericAtom(signal="speed", args=[args[0]], op="<=", value=0.5),
            ]),
        )

    if name == "yield_to":
        v, p = args[0], args[1]
        # collision surrogate: distance <= 1.0m (conservative centroid-based)
        no_collision = Always(
            interval=[0.0, T],
            child=NumericAtom(signal="distance", args=[v, p], op=">", value=1.0),
        )
        return Eventually(
            interval=[0.0, T],
            child=And(items=[
                # vehicle approaches stopbar
                Eventually(
                    interval=[0.0, T],
                    child=And(items=[
                        MapAtom(predicate="on_stopbar", args=[v]),
                        NumericAtom(signal="speed", args=[v], op=">", value=0.5),
                    ]),
                ),
                # pedestrian transitions from pedwait to crosswalk
                Until(
                    interval=[0.0, T],
                    left=MapAtom(predicate="in_pedwait", args=[p]),
                    right=MapAtom(predicate="in_crosswalk", args=[p]),
                ),
                # vehicle brakes hard at some point
                Eventually(
                    interval=[0.0, T],
                    child=NumericAtom(signal="accel", args=[v], op="<=", value=-2.5),
                ),
                # no collision throughout
                no_collision,
            ]),
        )

    raise ValueError(f"No expansion defined for event macro: '{name}'")


def _resolve_params(node: EventAtom) -> dict[str, Any]:
    """Merge user overrides with macro defaults."""
    spec = EVENT_MACROS[node.name]
    params: dict[str, Any] = {}
    for p in spec.params:
        params[p.name] = p.default
    params.update(node.params)
    return params
