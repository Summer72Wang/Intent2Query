"""Rule-based NL -> DSL parser wrapper.

Wraps the existing deterministic regex/lexicon pipeline behind
the NLParser protocol interface.
"""

from __future__ import annotations

import time

from intent2query.dsl.validator import validate_query
from intent2query.parser.compiler import compile_frame
from intent2query.parser.extractor import extract
from intent2query.parser.parser_interface import ParseResult


class RuleBasedParser:
    """Deterministic rule-based NL -> DSL parser.

    Uses regex templates and lexicon matching. Fast, deterministic,
    but limited to patterns defined in lexicon.py.
    """

    def parse(self, nl_query: str) -> ParseResult:
        t0 = time.time()
        warnings: list[str] = []
        errors: list[str] = []

        try:
            frame = extract(nl_query)
            warnings.extend(frame.warnings)

            if not frame.atoms:
                return ParseResult(
                    success=False,
                    errors=[f"No predicate atoms extracted from: {nl_query!r}"],
                    warnings=warnings,
                    provider="rule",
                    model="regex+lexicon",
                    latency_ms=int((time.time() - t0) * 1000),
                )

            query = compile_frame(frame)
            report = validate_query(query)
            warnings.extend(report.warnings)
            errors.extend(report.errors)

            return ParseResult(
                success=report.ok,
                query=query if report.ok else None,
                warnings=warnings,
                errors=errors,
                provider="rule",
                model="regex+lexicon",
                latency_ms=int((time.time() - t0) * 1000),
            )

        except Exception as e:
            return ParseResult(
                success=False,
                errors=[str(e)],
                warnings=warnings,
                provider="rule",
                model="regex+lexicon",
                latency_ms=int((time.time() - t0) * 1000),
            )
