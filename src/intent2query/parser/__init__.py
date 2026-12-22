"""Intent2Query NL -> DSL pipeline."""

from intent2query.parser.compiler import compile_frame
from intent2query.parser.extractor import extract
from intent2query.parser.frame import FrameAtom, Mention, QueryFrame, TemporalLink
from intent2query.parser.pipeline import CompiledQuery, nl_query, nl_to_ir
from intent2query.parser.llm_pipeline import MockLLM, llm_to_ir, make_llm_parser
from intent2query.parser.parser_interface import NLParser, ParseResult
from intent2query.parser.dispatcher import create_parser, get_parser_mode

__all__ = [
    # Core pipeline
    "extract",
    "compile_frame",
    "nl_to_ir",
    "nl_query",
    "CompiledQuery",
    "QueryFrame",
    "Mention",
    "FrameAtom",
    "TemporalLink",
    # LLM pipeline
    "llm_to_ir",
    "make_llm_parser",
    "MockLLM",
    # Parser interface
    "NLParser",
    "ParseResult",
    "create_parser",
    "get_parser_mode",
]
