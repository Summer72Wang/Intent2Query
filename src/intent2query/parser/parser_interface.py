"""Parser interface and result types for NL -> DSL parsing.

Defines the protocol that all parser implementations must follow,
and the rich result type that captures parse diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from intent2query.dsl.ast import Query


@dataclass
class ParseResult:
    """Rich result from an NL -> DSL parse attempt.

    Contains the AST if successful, plus diagnostics for debugging
    and evaluation.
    """

    success: bool
    query: Optional[Query] = None
    raw_text: str = ""
    raw_json: Any = None
    repaired: bool = False
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    latency_ms: int = 0


class NLParser(Protocol):
    """Protocol for NL -> DSL parsers.

    All parsers must implement this interface so they can be
    swapped at runtime via PARSER_MODE configuration.
    """

    def parse(self, nl_query: str) -> ParseResult:
        """Parse a natural language query into a DSL Query.

        Returns a ParseResult with success=True and a valid Query
        if parsing succeeded, or success=False with error details.
        """
        ...
