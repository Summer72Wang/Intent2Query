"""Human-readable pretty printer for the DSL AST."""

from __future__ import annotations

from intent2query.dsl.ast import (
    Always,
    And,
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


def pretty(query: Query) -> str:
    """Format a Query AST as a human-readable multi-line string."""
    lines: list[str] = ["Query {"]
    # Bindings
    lines.append("  bindings:")
    for b in query.bindings:
        lines.append(f"    {b.name}: {b.agent_type}")
    # Constraints
    if query.constraints:
        lines.append("  constraints:")
        for c in query.constraints:
            lines.append(f"    {c.left} != {c.right}")
    # Body
    lines.append("  where:")
    lines.append(_fmt(query.body, depth=2))
    lines.append("}")
    return "\n".join(lines)


def _fmt(node: Formula, depth: int = 0) -> str:
    """Recursively format a formula node with indentation."""
    indent = "  " * depth

    if isinstance(node, NumericAtom):
        args = ", ".join(node.args)
        return f"{indent}{node.signal}({args}) {node.op} {node.value}"

    if isinstance(node, RelationalAtom):
        args = ", ".join(node.args)
        params = _params(node.params)
        return f"{indent}{node.predicate}({args}){params}"

    if isinstance(node, MapAtom):
        args = ", ".join(node.args)
        params = _params(node.params)
        return f"{indent}{node.predicate}({args}){params}"

    if isinstance(node, EventAtom):
        args = ", ".join(node.args)
        params = _params(node.params)
        return f"{indent}{node.name}({args}){params}"

    if isinstance(node, Not):
        return f"{indent}NOT(\n{_fmt(node.child, depth + 1)}\n{indent})"

    if isinstance(node, And):
        inner = "\n".join(_fmt(i, depth + 1) for i in node.items)
        return f"{indent}AND(\n{inner}\n{indent})"

    if isinstance(node, Or):
        inner = "\n".join(_fmt(i, depth + 1) for i in node.items)
        return f"{indent}OR(\n{inner}\n{indent})"

    if isinstance(node, Eventually):
        iv = _interval(node.interval)
        return f"{indent}F{iv}(\n{_fmt(node.child, depth + 1)}\n{indent})"

    if isinstance(node, Always):
        iv = _interval(node.interval)
        return f"{indent}G{iv}(\n{_fmt(node.child, depth + 1)}\n{indent})"

    if isinstance(node, Until):
        iv = _interval(node.interval)
        return (
            f"{indent}(\n{_fmt(node.left, depth + 1)}\n"
            f"{indent}) U{iv} (\n{_fmt(node.right, depth + 1)}\n{indent})"
        )

    return f"{indent}<?{type(node).__name__}?>"


def _interval(iv: list[float]) -> str:
    return f"[{iv[0]},{iv[1]}]"


def _params(params: dict) -> str:
    if not params:
        return ""
    kv = ", ".join(f"{k}={v}" for k, v in params.items())
    return f" {{{kv}}}"
