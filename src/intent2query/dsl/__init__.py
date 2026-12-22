"""STL-backbone spatiotemporal multi-agent query DSL.

Replaces the old IR (Program / AgentVar / IntervalVar / PredicateCall / Allen).
"""

from intent2query.dsl.ast import (
    AGENT_TYPES,
    UNTYPED,
    COMPARATORS,
    FORMULA_KINDS,
    Always,
    And,
    Binding,
    Comparator,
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
from intent2query.dsl.macros import DEFAULT_HORIZON, expand
from intent2query.dsl.pretty_print import pretty
from intent2query.dsl.registry import (
    EVENT_MACROS,
    MAP_PREDICATES,
    RELATIONAL_PREDICATES,
    SIGNALS,
    MacroSpec,
    MapSpec,
    ParamSpec,
    RelationalSpec,
    SignalSpec,
    get_macro,
    get_map_predicate,
    get_relational,
    get_signal,
    list_macros,
    list_map_predicates,
    list_relational,
    list_signals,
    lookup_any,
)
from intent2query.dsl.serializer import from_dict, from_json, to_dict, to_json
from intent2query.dsl.validator import ValidationReport, validate_query

__all__ = [
    # AST nodes
    "Query", "Binding", "Constraint", "Formula",
    "NumericAtom", "RelationalAtom", "MapAtom", "EventAtom",
    "Not", "And", "Or", "Eventually", "Always", "Until",
    # Types
    "AGENT_TYPES", "UNTYPED", "COMPARATORS", "FORMULA_KINDS", "Comparator",
    # Registry
    "SIGNALS", "RELATIONAL_PREDICATES", "MAP_PREDICATES", "EVENT_MACROS",
    "SignalSpec", "RelationalSpec", "MapSpec", "MacroSpec", "ParamSpec",
    "get_signal", "get_relational", "get_map_predicate", "get_macro",
    "list_signals", "list_relational", "list_map_predicates", "list_macros",
    "lookup_any",
    # Macros
    "expand", "DEFAULT_HORIZON",
    # Serialization
    "to_dict", "to_json", "from_dict", "from_json",
    # Validation
    "validate_query", "ValidationReport",
    # Pretty printing
    "pretty",
]
