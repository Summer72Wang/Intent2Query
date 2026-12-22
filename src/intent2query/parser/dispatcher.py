"""Parser dispatcher: selects and runs the appropriate NL -> DSL parser.

Supports PARSER_MODE=rule|llm|gcd.
  - rule: deterministic regex+lexicon (fast, narrow coverage)
  - llm:  local LLM through Ollama (model from LLM_MODEL, default qwen2.5:7b)
  - gcd:  grammar-constrained local model decoding (broad, needs torch)
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from intent2query.parser.parser_interface import NLParser, ParseResult

logger = logging.getLogger(__name__)

PARSER_MODES = ("rule", "llm", "gcd")


def get_parser_mode() -> str:
    """Read PARSER_MODE from environment, defaulting to 'rule'."""
    mode = os.environ.get("PARSER_MODE", "rule").lower().strip()
    if mode not in PARSER_MODES:
        logger.warning(f"Unknown PARSER_MODE={mode!r}, falling back to 'rule'")
        return "rule"
    return mode


def create_parser(mode: Optional[str] = None) -> NLParser:
    """Create a parser instance for the given mode.

    Args:
        mode: One of 'rule', 'llm', 'gcd'. If None, reads PARSER_MODE env.
    """
    if mode is None:
        mode = get_parser_mode()

    if mode == "rule":
        from intent2query.parser.rule_parser import RuleBasedParser
        return RuleBasedParser()

    if mode == "llm":
        from intent2query.parser.ollama_parser import OllamaParser
        return OllamaParser(model=os.environ.get("LLM_MODEL", "qwen2.5:7b"), temperature=0.0)

    if mode == "gcd":
        from intent2query.parser.gcd_parser import GCDParser
        return GCDParser()

    raise ValueError(f"Unknown parser mode: {mode!r}")
