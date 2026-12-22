"""End-to-end NL -> DSL Query -> validation -> execution pipeline.

Replaces the old IR pipeline with the STL-backbone DSL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from intent2query.dsl.ast import Query
from intent2query.dsl.validator import ValidationReport, validate_query
from intent2query.execution.runner import execute_query_batch
from intent2query.execution.witness import ExecutionResult
from intent2query.parser.compiler import compile_frame
from intent2query.parser.extractor import extract
from intent2query.parser.frame import QueryFrame
from intent2query.world.schemas import Scene


@dataclass(slots=True)
class CompiledQuery:
    """Result of parsing and compiling a natural language query."""

    text: str
    frame: QueryFrame
    query: Query
    report: ValidationReport
    parser_warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.report.ok

    # Backwards-compatible alias
    @property
    def program(self) -> Query:
        return self.query


def nl_to_ir(text: str) -> CompiledQuery:
    """Parse and compile NL text to DSL Query. Validates but does not execute."""
    frame = extract(text)
    if not frame.atoms:
        raise ValueError(
            f"could not extract any predicate atoms from query: {text!r}"
        )
    query = compile_frame(frame)
    report = validate_query(query)
    return CompiledQuery(
        text=text,
        frame=frame,
        query=query,
        report=report,
        parser_warnings=list(frame.warnings),
    )


def nl_query(
    text: str,
    scenes: Iterable[Scene],
    *,
    mode: str = "find_first",
) -> tuple[CompiledQuery, list[ExecutionResult]]:
    """Compile a query and execute it against ``scenes``."""
    compiled = nl_to_ir(text)
    if not compiled.ok:
        return compiled, []
    results = execute_query_batch(compiled.query, list(scenes), mode=mode)
    return compiled, results
