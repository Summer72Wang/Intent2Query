"""Prompt construction for grammar-constrained DSL decoding.

Builds a compact prompt that semantically guides the LM while grammar
constraints handle structural validity. The prompt focuses on intent
understanding, not JSON formatting (grammar handles that).
"""

from __future__ import annotations

from intent2query.dsl.registry import EVENT_MACROS, MAP_PREDICATES, RELATIONAL_PREDICATES

# Few-shot examples: NL -> compact DSL JSON
EXAMPLES = [
    (
        "a vehicle brakes hard",
        '{"bindings":[{"name":"V1","type":"Vehicle"}],"body":{"kind":"EventAtom","name":"hard_brake","args":["V1"]}}',
    ),
    (
        "a vehicle turns left",
        '{"bindings":[{"name":"V1","type":"Vehicle"}],"body":{"kind":"EventAtom","name":"turn_left","args":["V1"]}}',
    ),
    (
        "a vehicle moves before it stops",
        '{"bindings":[{"name":"V1","type":"Vehicle"}],"body":{"kind":"Until","interval":[0.0,30.0],"left":{"kind":"EventAtom","name":"moving","args":["V1"]},"right":{"kind":"EventAtom","name":"stop","args":["V1"]}}}',
    ),
    (
        "a vehicle has a near miss with a pedestrian",
        '{"bindings":[{"name":"V1","type":"Vehicle"},{"name":"P1","type":"Pedestrian"}],"constraints":[{"kind":"distinct","left":"V1","right":"P1"}],"body":{"kind":"EventAtom","name":"near_miss","args":["V1","P1"]}}',
    ),
    (
        "a pedestrian crosses from sidewalk into crosswalk",
        '{"bindings":[{"name":"P1","type":"Pedestrian"}],"body":{"kind":"EventAtom","name":"cross_from_sidewalk","args":["P1"]}}',
    ),
    (
        "a vehicle yields to a pedestrian",
        '{"bindings":[{"name":"V1","type":"Vehicle"},{"name":"P1","type":"Pedestrian"}],"constraints":[{"kind":"distinct","left":"V1","right":"P1"}],"body":{"kind":"EventAtom","name":"yield_to","args":["V1","P1"]}}',
    ),
]


def _macro_list() -> str:
    lines = []
    for name, spec in sorted(EVENT_MACROS.items()):
        lines.append(f"  {name}(arity={spec.arity}): {spec.description}")
    return "\n".join(lines)


def _relational_list() -> str:
    lines = []
    for name, spec in sorted(RELATIONAL_PREDICATES.items()):
        lines.append(f"  {name}(arity={spec.arity}): {spec.description}")
    return "\n".join(lines)


def build_gcd_prompt(nl_query: str) -> str:
    """Build the full prompt for grammar-constrained generation.

    The prompt is compact since grammar constraints handle structure.
    Focus is on semantic guidance: what predicates to use, variable naming.
    """
    examples_block = "\n".join(
        f"Q: {nl}\nA: {dsl}" for nl, dsl in EXAMPLES
    )

    return f"""You translate traffic queries to JSON. Use EventAtom macros when available.

Macros:
{_macro_list()}

Relations:
{_relational_list()}

Variables: V1,V2 for vehicles, P1,P2 for pedestrians, C1,C2 for cyclists.
Types: Vehicle, Pedestrian, Cyclist.
Temporal: "before"/"until" -> Until, "while" -> And.

{examples_block}

Q: {nl_query}
A: """
