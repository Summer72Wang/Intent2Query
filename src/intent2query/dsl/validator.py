"""DSL validator: type checking, reference resolution, semantic checks.

Validates a Query AST against the registry before execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from intent2query.dsl.ast import (
    AGENT_TYPES,
    UNTYPED,
    COMPARATORS,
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
from intent2query.dsl.registry import (
    EVENT_MACROS,
    MAP_PREDICATES,
    RELATIONAL_PREDICATES,
    SIGNALS,
)


@dataclass
class ValidationReport:
    """Collects errors (blocking) and warnings (non-blocking) from validation."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def merge(self, other: ValidationReport) -> None:
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)


def validate_query(query: Query) -> ValidationReport:
    """Validate a Query AST.

    Checks:
    1. Binding declarations (unique names, valid agent types)
    2. Constraint references and validity
    3. Formula body: variable references, arity, types, intervals, params
    4. Semantic checks: contradictions, unused bindings
    """
    report = ValidationReport()
    declared = _check_bindings(query.bindings, report)
    _check_constraints(query.constraints, declared, report)
    if query.body is None:
        report.errors.append("Query body is empty")
        return report
    used = set[str]()
    _check_formula(query.body, declared, used, report)
    # Unused binding warnings
    for name in declared:
        if name not in used:
            report.warnings.append(f"Binding '{name}' declared but never used")
    # Contradiction detection on top-level And
    if isinstance(query.body, And):
        _detect_contradictions(query.body.items, report)
    return report


# ---------------------------------------------------------------------------
# Internal validation helpers
# ---------------------------------------------------------------------------

def _check_bindings(bindings: list[Binding], report: ValidationReport) -> dict[str, str]:
    """Check binding declarations. Returns name -> agent_type map."""
    declared: dict[str, str] = {}
    for b in bindings:
        if b.name in declared:
            report.errors.append(f"Duplicate binding name: '{b.name}'")
        if b.agent_type not in AGENT_TYPES and b.agent_type != UNTYPED:
            report.errors.append(
                f"Invalid agent type '{b.agent_type}' for binding '{b.name}'. "
                f"Valid types: {sorted(AGENT_TYPES)}"
            )
        declared[b.name] = b.agent_type
    return declared


def _check_constraints(
    constraints: list[Constraint],
    declared: dict[str, str],
    report: ValidationReport,
) -> None:
    for c in constraints:
        if c.left not in declared:
            report.errors.append(f"Constraint references undeclared variable: '{c.left}'")
        if c.right not in declared:
            report.errors.append(f"Constraint references undeclared variable: '{c.right}'")
        if c.left == c.right:
            report.warnings.append(f"Trivially unsatisfiable constraint: {c.left} != {c.right}")


def _check_formula(
    node: Formula,
    declared: dict[str, str],
    used: set[str],
    report: ValidationReport,
) -> None:
    """Recursively validate a formula node."""
    if isinstance(node, NumericAtom):
        _check_numeric_atom(node, declared, used, report)
    elif isinstance(node, RelationalAtom):
        _check_relational_atom(node, declared, used, report)
    elif isinstance(node, MapAtom):
        _check_map_atom(node, declared, used, report)
    elif isinstance(node, EventAtom):
        _check_event_atom(node, declared, used, report)
    elif isinstance(node, Not):
        _check_formula(node.child, declared, used, report)
    elif isinstance(node, And):
        for item in node.items:
            _check_formula(item, declared, used, report)
    elif isinstance(node, Or):
        for item in node.items:
            _check_formula(item, declared, used, report)
    elif isinstance(node, (Eventually, Always)):
        _check_interval(node.interval, report)
        _check_formula(node.child, declared, used, report)
    elif isinstance(node, Until):
        _check_interval(node.interval, report)
        _check_formula(node.left, declared, used, report)
        _check_formula(node.right, declared, used, report)
    else:
        report.errors.append(f"Unknown formula node type: {type(node).__name__}")


def _check_numeric_atom(
    node: NumericAtom,
    declared: dict[str, str],
    used: set[str],
    report: ValidationReport,
) -> None:
    # Check signal exists
    spec = SIGNALS.get(node.signal)
    if spec is None:
        report.errors.append(f"Unknown signal: '{node.signal}'")
    else:
        if len(node.args) != spec.arity:
            report.errors.append(
                f"Signal '{node.signal}' expects {spec.arity} args, got {len(node.args)}"
            )
    # Check comparator
    if node.op not in COMPARATORS:
        report.errors.append(f"Invalid comparator: '{node.op}'")
    # Check variable references
    for arg in node.args:
        if arg not in declared:
            report.errors.append(f"Undeclared variable '{arg}' in NumericAtom")
        used.add(arg)


def _check_relational_atom(
    node: RelationalAtom,
    declared: dict[str, str],
    used: set[str],
    report: ValidationReport,
) -> None:
    spec = RELATIONAL_PREDICATES.get(node.predicate)
    if spec is None:
        report.errors.append(f"Unknown relational predicate: '{node.predicate}'")
    else:
        if len(node.args) != spec.arity:
            report.errors.append(
                f"Relational '{node.predicate}' expects {spec.arity} args, got {len(node.args)}"
            )
        _check_params(node.predicate, node.params, spec.params, report)
        if spec.approximate:
            report.warnings.append(
                f"Relational predicate '{node.predicate}' uses approximate "
                f"semantics (no lane-level geometry)"
            )
    for arg in node.args:
        if arg not in declared:
            report.errors.append(f"Undeclared variable '{arg}' in RelationalAtom")
        used.add(arg)


def _check_map_atom(
    node: MapAtom,
    declared: dict[str, str],
    used: set[str],
    report: ValidationReport,
) -> None:
    spec = MAP_PREDICATES.get(node.predicate)
    if spec is None:
        report.errors.append(f"Unknown map predicate: '{node.predicate}'")
    else:
        if len(node.args) != spec.arity:
            report.errors.append(
                f"Map predicate '{node.predicate}' expects {spec.arity} args, got {len(node.args)}"
            )
        if spec.requires_map:
            report.warnings.append(
                f"Map predicate '{node.predicate}' requires zone polygon data; "
                f"will fail gracefully if absent"
            )
    for arg in node.args:
        if arg not in declared:
            report.errors.append(f"Undeclared variable '{arg}' in MapAtom")
        used.add(arg)


def _check_event_atom(
    node: EventAtom,
    declared: dict[str, str],
    used: set[str],
    report: ValidationReport,
) -> None:
    spec = EVENT_MACROS.get(node.name)
    if spec is None:
        report.errors.append(f"Unknown event macro: '{node.name}'")
    else:
        if len(node.args) != spec.arity:
            report.errors.append(
                f"Event macro '{node.name}' expects {spec.arity} args, got {len(node.args)}"
            )
        _check_params(node.name, node.params, spec.params, report)
        # Type-check per-arg constraints
        if spec.agent_types:
            for i, (arg, req_type) in enumerate(zip(node.args, spec.agent_types)):
                if req_type and arg in declared and declared[arg] not in (req_type, UNTYPED):
                    report.warnings.append(
                        f"Event '{node.name}' arg {i} ('{arg}') expects type "
                        f"'{req_type}', got '{declared[arg]}'"
                    )
        if spec.requires_map:
            report.warnings.append(
                f"Event macro '{node.name}' requires map data; "
                f"will fail gracefully if absent"
            )
    for arg in node.args:
        if arg not in declared:
            report.errors.append(f"Undeclared variable '{arg}' in EventAtom")
        used.add(arg)


def _check_interval(interval: list[float], report: ValidationReport) -> None:
    """Validate a temporal interval [a, b]."""
    if len(interval) != 2:
        report.errors.append(f"Interval must have exactly 2 elements, got {len(interval)}")
        return
    a, b = interval
    if a < 0:
        report.errors.append(f"Interval lower bound must be >= 0, got {a}")
    if b < a:
        report.errors.append(f"Interval upper bound {b} < lower bound {a}")


def _check_params(
    name: str,
    actual: dict[str, Any],
    specs: list[Any],
    report: ValidationReport,
) -> None:
    """Check parameter names and bounds against spec."""
    known = {s.name for s in specs}
    spec_map = {s.name: s for s in specs}
    for k, v in actual.items():
        if k not in known:
            report.errors.append(f"Unknown parameter '{k}' for '{name}'")
            continue
        s = spec_map[k]
        if s.py_type == float:
            try:
                fv = float(v)
            except (TypeError, ValueError):
                report.errors.append(f"Parameter '{k}' for '{name}' must be numeric, got {v!r}")
                continue
            if s.min_value is not None and fv < s.min_value:
                report.warnings.append(
                    f"Parameter '{k}'={fv} for '{name}' below min {s.min_value}"
                )
            if s.max_value is not None and fv > s.max_value:
                report.warnings.append(
                    f"Parameter '{k}'={fv} for '{name}' above max {s.max_value}"
                )


# ---------------------------------------------------------------------------
# Contradiction detection
# ---------------------------------------------------------------------------

_CONTRADICTIONS: list[frozenset[str]] = [
    frozenset({"moving", "stop"}),
    frozenset({"hard_brake", "accelerating"}),
    frozenset({"turn_left", "turn_right"}),
]


def _detect_contradictions(items: list[Formula], report: ValidationReport) -> None:
    """Check for contradictory event macros on the same agent in a conjunction."""
    # Collect (event_name, frozenset_of_args) pairs
    events: list[tuple[str, frozenset[str]]] = []
    for item in items:
        if isinstance(item, EventAtom):
            events.append((item.name, frozenset(item.args)))
    # Check pairs
    for i, (n1, a1) in enumerate(events):
        for n2, a2 in events[i + 1 :]:
            if a1 == a2 and frozenset({n1, n2}) in _CONTRADICTIONS:
                report.warnings.append(
                    f"Potential contradiction: '{n1}' and '{n2}' "
                    f"on same agent(s) {sorted(a1)}"
                )
