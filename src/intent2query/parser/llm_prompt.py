"""Prompt builder for the LLM-assisted NL -> DSL parser.

Builds a system prompt describing the new STL-backbone DSL schema,
the signal/predicate/macro registry, and the expected JSON output format.
"""

from __future__ import annotations

from intent2query.dsl.registry import (
    EVENT_MACROS,
    MAP_PREDICATES,
    RELATIONAL_PREDICATES,
    SIGNALS,
)


def _signal_docs() -> str:
    lines: list[str] = []
    for name, spec in sorted(SIGNALS.items()):
        args = ", ".join(f"agent{i+1}" for i in range(spec.arity))
        lines.append(f"  {name}({args}) [{spec.unit}] — {spec.description}")
    return "\n".join(lines)


def _relational_docs() -> str:
    lines: list[str] = []
    for name, spec in sorted(RELATIONAL_PREDICATES.items()):
        args = ", ".join(f"agent{i+1}" for i in range(spec.arity))
        lines.append(f"  {name}({args}) — {spec.description}")
    return "\n".join(lines)


def _map_docs() -> str:
    lines: list[str] = []
    for name, spec in sorted(MAP_PREDICATES.items()):
        lines.append(f"  {name}(agent) — {spec.description}")
    return "\n".join(lines)


def _macro_docs() -> str:
    lines: list[str] = []
    for name, spec in sorted(EVENT_MACROS.items()):
        args = ", ".join(f"agent{i+1}" for i in range(spec.arity))
        param_str = ""
        if spec.params:
            ps = ", ".join(f"{p.name}={p.default}" for p in spec.params)
            param_str = f"  params: {ps}"
        lines.append(f"  {name}({args}) — {spec.description}")
        if spec.expansion_doc:
            lines.append(f"    expands to: {spec.expansion_doc}")
        if param_str:
            lines.append(param_str)
    return "\n".join(lines)


SYSTEM_PROMPT = f"""You are a compiler that translates natural-language traffic scenario queries into a formal JSON query using an STL-backbone DSL.

## Output schema

Return a single JSON object (no markdown, no explanation) with this structure:

{{
  "bindings": [
    {{"name": "<var>", "type": "<AgentType>"}}
  ],
  "constraints": [
    {{"kind": "distinct", "left": "<var>", "right": "<var>"}}
  ],
  "body": <Formula>
}}

### Agent types (use exactly these strings):
Vehicle, Pedestrian, Cyclist

### Formula nodes

NumericAtom (signal comparison):
  {{"kind": "NumericAtom", "signal": "<signal>", "args": ["<var>", ...], "op": "<comparator>", "value": <number>}}
  Comparators: >, >=, <, <=, ==, !=

RelationalAtom (geometric predicate):
  {{"kind": "RelationalAtom", "predicate": "<pred>", "args": ["<var>", ...], "params": {{}}}}

MapAtom (map-aware predicate):
  {{"kind": "MapAtom", "predicate": "<pred>", "args": ["<var>"], "params": {{}}}}

EventAtom (named event macro):
  {{"kind": "EventAtom", "name": "<macro>", "args": ["<var>", ...], "params": {{}}}}

Not:  {{"kind": "Not", "child": <Formula>}}
And:  {{"kind": "And", "items": [<Formula>, ...]}}
Or:   {{"kind": "Or", "items": [<Formula>, ...]}}

Eventually (bounded):
  {{"kind": "Eventually", "interval": [<a>, <b>], "child": <Formula>}}

Always (bounded):
  {{"kind": "Always", "interval": [<a>, <b>], "child": <Formula>}}

Until (bounded):
  {{"kind": "Until", "interval": [<a>, <b>], "left": <Formula>, "right": <Formula>}}

### Available signals

{_signal_docs()}

### Available relational predicates

{_relational_docs()}

### Available map predicates

{_map_docs()}

### Available event macros

{_macro_docs()}

## Rules

1. Each distinct entity in the query gets its own binding with a unique name.
2. For temporal ordering ("before", "then", "after"), use Until or nested Eventually.
3. For "while" or "and" (simultaneous), use And.
4. Use EventAtom for high-level behaviors (moving, stop, hard_brake, near_miss, etc.).
5. Use NumericAtom for explicit threshold comparisons (speed > X, distance < Y).
6. Use MapAtom for zone-based predicates (in_crosswalk, on_stopbar, etc.).
7. Temporal intervals [a, b] are in seconds. Use [0, 30] as default scene horizon.
8. Add distinct constraints between all binding pairs.
9. Only use signals, predicates, and macros from the lists above.
10. Do not include explanation text — output only the JSON object.
"""


def build_messages(nl_query: str) -> list[dict[str, str]]:
    """Build the [system, user] message list for the LLM call."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": nl_query},
    ]
