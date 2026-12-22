"""LLM-assisted NL -> DSL Query pipeline.

Wraps prompt builder, JSON extractor, normalizer, optional repair, and
validator into a single ``llm_to_ir`` function that returns a CompiledQuery.
"""

from __future__ import annotations

from typing import Callable, Optional

from intent2query.dsl.serializer import from_dict
from intent2query.dsl.validator import validate_query
from intent2query.parser.frame import QueryFrame
from intent2query.parser.llm_prompt import build_messages
from intent2query.parser.llm_repair import repair_query_dict
from intent2query.parser.llm_schema import extract_json, normalize_query_dict
from intent2query.parser.pipeline import CompiledQuery

# Type for the injected LLM callable.
LLMCallable = Callable[[list[dict[str, str]]], str]


def llm_to_ir(
    text: str,
    llm_fn: LLMCallable,
    *,
    repair: bool = True,
) -> CompiledQuery:
    """Compile an NL query into a DSL Query via an LLM call."""
    messages = build_messages(text)
    raw_response = llm_fn(messages)
    warnings: list[str] = []

    # Extract JSON.
    d = extract_json(raw_response)
    if d is None:
        raise ValueError(f"LLM response contained no valid JSON: {raw_response[:200]!r}")

    # Normalize.
    d = normalize_query_dict(d)

    # Optional repair.
    if repair:
        d, repair_log = repair_query_dict(d)
        warnings.extend(repair_log)

    # Compile.
    query = from_dict(d)
    report = validate_query(query)

    return CompiledQuery(
        text=text,
        frame=QueryFrame(text=text),
        query=query,
        report=report,
        parser_warnings=warnings,
    )


def make_llm_parser(
    llm_fn: LLMCallable,
    *,
    repair: bool = True,
) -> Callable[[str], CompiledQuery]:
    """Return a parser function compatible with the ablation runner."""

    def parser(text: str) -> CompiledQuery:
        return llm_to_ir(text, llm_fn, repair=repair)

    return parser


class MockLLM:
    """A canned-response LLM for testing without network calls."""

    def __init__(self, responses: dict[str, str], *, default: Optional[str] = None):
        self._responses = responses
        self._default = default
        self.calls: list[list[dict[str, str]]] = []

    def __call__(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        user_msg = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"),
            "",
        )
        if user_msg in self._responses:
            return self._responses[user_msg]
        if self._default is not None:
            return self._default
        raise KeyError(f"MockLLM has no response for query: {user_msg!r}")
