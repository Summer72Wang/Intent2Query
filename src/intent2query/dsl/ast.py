"""STL-backbone spatiotemporal multi-agent query DSL -- AST node definitions.

This module defines the typed abstract syntax tree for the Intent2Query DSL.
It replaces the old IR based on Program / AgentVar / IntervalVar / PredicateCall
/ Allen relations with an STL-style bounded temporal logic over continuous signals.

Formal language: L_I2Q = (T, X, S, R, M, E, Phi, rho)
  T: agent types
  X: typed query variables
  S: continuous signal algebra
  R: geometric relational predicates
  M: map-aware predicates
  E: event macros
  Phi: temporal logic formula language
  rho: quantitative robustness semantics
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Union


# ---------------------------------------------------------------------------
# Agent types (T) and typed variables (X)
# ---------------------------------------------------------------------------

AgentType = Literal["Vehicle", "Pedestrian", "Cyclist", "Any"]

AGENT_TYPES: frozenset[str] = frozenset({"Vehicle", "Pedestrian", "Cyclist"})
# An untyped variable may bind an agent of any class (used by gold programs such as
# "any agent stops"); the front ends only emit the three concrete types.
UNTYPED: str = "Any"


@dataclass(slots=True)
class Binding:
    """Declares a typed agent query variable.

    Example: Binding(name="v", agent_type="Vehicle")
    """

    name: str
    agent_type: AgentType


@dataclass(slots=True)
class Constraint:
    """A distinctness or equality constraint between two bound variables.

    Example: Constraint(kind="distinct", left="v", right="p")
    """

    kind: Literal["distinct"]
    left: str
    right: str


# ---------------------------------------------------------------------------
# Comparison operators
# ---------------------------------------------------------------------------

Comparator = Literal[">", ">=", "<", "<=", "==", "!="]

COMPARATORS: frozenset[str] = frozenset({">", ">=", "<", "<=", "==", "!="})


# ---------------------------------------------------------------------------
# Formula nodes (Phi)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class NumericAtom:
    """Atomic numeric signal comparison.

    Example: speed(v) > 0.5
    Serialized kind: "NumericAtom"
    """

    kind: Literal["NumericAtom"] = field(default="NumericAtom", init=False)
    signal: str
    args: list[str]
    op: Comparator
    value: float


@dataclass(slots=True)
class RelationalAtom:
    """Geometric relational predicate (boolean-valued at each time step).

    Example: near(v, p)  -- distance(v,p) <= threshold
    Serialized kind: "RelationalAtom"
    """

    kind: Literal["RelationalAtom"] = field(default="RelationalAtom", init=False)
    predicate: str
    args: list[str]
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MapAtom:
    """Map-aware predicate grounded on intersection zone polygons.

    Example: in_crosswalk(p)
    Serialized kind: "MapAtom"
    """

    kind: Literal["MapAtom"] = field(default="MapAtom", init=False)
    predicate: str
    args: list[str]
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EventAtom:
    """Named event macro invocation (expanded before or during evaluation).

    Example: hard_brake(v), near_miss(v, p), yield_to(v, p)
    Serialized kind: "EventAtom"
    """

    kind: Literal["EventAtom"] = field(default="EventAtom", init=False)
    name: str
    args: list[str]
    params: dict[str, Any] = field(default_factory=dict)


# --- Boolean combinators ---------------------------------------------------

@dataclass(slots=True)
class Not:
    """Logical negation."""

    kind: Literal["Not"] = field(default="Not", init=False)
    child: Formula


@dataclass(slots=True)
class And:
    """Logical conjunction (variadic)."""

    kind: Literal["And"] = field(default="And", init=False)
    items: list[Formula]


@dataclass(slots=True)
class Or:
    """Logical disjunction (variadic)."""

    kind: Literal["Or"] = field(default="Or", init=False)
    items: list[Formula]


# --- STL temporal operators ------------------------------------------------

@dataclass(slots=True)
class Eventually:
    """Bounded eventually: F_[a,b] phi.

    There exists t' in [t+a, t+b] such that phi holds at t'.
    """

    kind: Literal["Eventually"] = field(default="Eventually", init=False)
    interval: list[float]  # [a, b] with 0 <= a <= b
    child: Formula


@dataclass(slots=True)
class Always:
    """Bounded always: G_[a,b] phi.

    For all t' in [t+a, t+b], phi holds at t'.
    """

    kind: Literal["Always"] = field(default="Always", init=False)
    interval: list[float]  # [a, b] with 0 <= a <= b
    child: Formula


@dataclass(slots=True)
class Until:
    """Bounded until: phi_left U_[a,b] phi_right.

    There exists t' in [t+a, t+b] such that phi_right holds at t'
    and for all t'' in [t, t'), phi_left holds at t''.
    """

    kind: Literal["Until"] = field(default="Until", init=False)
    interval: list[float]  # [a, b] with 0 <= a <= b
    left: Formula
    right: Formula


# --- Union type for all formulas -------------------------------------------

Formula = Union[
    NumericAtom,
    RelationalAtom,
    MapAtom,
    EventAtom,
    Not,
    And,
    Or,
    Eventually,
    Always,
    Until,
]

# Fix forward references for dataclasses that reference Formula
Not.__dataclass_fields__["child"].type = Formula
And.__dataclass_fields__["items"].type = list[Formula]
Or.__dataclass_fields__["items"].type = list[Formula]
Eventually.__dataclass_fields__["child"].type = Formula
Always.__dataclass_fields__["child"].type = Formula
Until.__dataclass_fields__["left"].type = Formula
Until.__dataclass_fields__["right"].type = Formula


# ---------------------------------------------------------------------------
# Top-level query container
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Query:
    """Top-level DSL query node.

    Contains typed agent bindings, optional constraints, and a formula body.

    Example JSON:
    {
        "bindings": [
            {"name": "v", "type": "Vehicle"},
            {"name": "p", "type": "Pedestrian"}
        ],
        "constraints": [{"kind": "distinct", "left": "v", "right": "p"}],
        "body": { ... formula ... }
    }
    """

    bindings: list[Binding]
    constraints: list[Constraint] = field(default_factory=list)
    body: Formula = field(default=None)  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Node kind registry (for deserialization dispatch)
# ---------------------------------------------------------------------------

FORMULA_KINDS: dict[str, type] = {
    "NumericAtom": NumericAtom,
    "RelationalAtom": RelationalAtom,
    "MapAtom": MapAtom,
    "EventAtom": EventAtom,
    "Not": Not,
    "And": And,
    "Or": Or,
    "Eventually": Eventually,
    "Always": Always,
    "Until": Until,
}
