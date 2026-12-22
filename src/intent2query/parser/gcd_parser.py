"""Grammar-Constrained Decoding (GCD) parser for NL -> DSL.

Uses a local HuggingFace model with grammar-constrained decoding to
translate natural language queries into valid DSL JSON.

The grammar state machine constrains every token to be grammar-valid,
then the result is validated by the DSL validator for semantic checks.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Optional

from intent2query.dsl.serializer import from_dict
from intent2query.dsl.validator import validate_query
from intent2query.gcd.dsl_grammar import GrammarState
from intent2query.gcd.local_model import LocalHFModel
from intent2query.gcd.logits_processor import GrammarLogitsProcessor
from intent2query.gcd.prompting import build_gcd_prompt
from intent2query.gcd.token_masking import TokenMaskComputer
from intent2query.parser.parser_interface import ParseResult

logger = logging.getLogger(__name__)


class GCDParser:
    """Grammar-constrained neural semantic parser.

    Generates DSL JSON using a local LM with grammar constraints that
    guarantee syntactic validity. Semantic validity is checked by the
    DSL validator after generation.

    The grammar state machine acts as a completion engine (following
    Baranowski & Hochgeschwender 2021): at each decoding step, it
    exposes valid next tokens, and the decoder chooses among them.

    Usage::

        parser = GCDParser()
        result = parser.parse("a vehicle brakes hard")
        if result.success:
            print(result.query)
    """

    def __init__(
        self,
        *,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        max_formula_depth: int = 5,
        use_input_dependent_grammar: bool = True,
    ) -> None:
        self._model = LocalHFModel(
            model_name=model_name,
            device=device,
            dtype=dtype,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        self._max_depth = max_formula_depth
        self._input_dependent = use_input_dependent_grammar
        self._mask_computer: Optional[TokenMaskComputer] = None

    def _ensure_mask_computer(self) -> TokenMaskComputer:
        if self._mask_computer is None:
            # Use model's actual output vocab size (may differ from tokenizer.vocab_size)
            model_vocab = self._model.model.config.vocab_size
            self._mask_computer = TokenMaskComputer(
                self._model.tokenizer, model_vocab_size=model_vocab,
            )
        return self._mask_computer

    def parse(self, nl_query: str) -> ParseResult:
        """Parse a natural language query using grammar-constrained decoding."""
        t0 = time.time()
        warnings: list[str] = []
        errors: list[str] = []

        try:
            # 1. Build input-dependent grammar
            grammar_kwargs = {"max_formula_depth": self._max_depth}
            if self._input_dependent:
                narrowing = _extract_grammar_hints(nl_query)
                grammar_kwargs.update(narrowing)
                if narrowing:
                    warnings.append(f"Grammar narrowing applied: {list(narrowing.keys())}")

            grammar_state = GrammarState(**grammar_kwargs)

            # 2. Build prompt
            prompt = build_gcd_prompt(nl_query)

            # 3. Build mask computer and logits processor
            mask_computer = self._ensure_mask_computer()
            processor = GrammarLogitsProcessor(
                grammar_state=grammar_state,
                mask_computer=mask_computer,
                tokenizer=self._model.tokenizer,
            )

            # 4. Generate with grammar constraints
            generated_text, diagnostics = self._model.generate_constrained(
                prompt=prompt,
                logits_processor=processor,
            )

            logger.info(
                f"GCD generated {diagnostics['generated_tokens']} tokens, "
                f"{diagnostics['forced_steps']} forced, "
                f"avg valid={diagnostics['avg_valid_tokens']:.1f}"
            )

        except Exception as e:
            return ParseResult(
                success=False,
                raw_text=str(e),
                errors=[f"GCD generation error: {e}"],
                provider="gcd",
                model=self._model.model_name,
                latency_ms=int((time.time() - t0) * 1000),
            )

        # 5. Parse JSON
        try:
            raw_json = json.loads(generated_text)
        except json.JSONDecodeError as e:
            return ParseResult(
                success=False,
                raw_text=generated_text,
                errors=[f"JSON parse error: {e}"],
                warnings=warnings,
                provider="gcd",
                model=self._model.model_name,
                latency_ms=int((time.time() - t0) * 1000),
            )

        # 6. Deserialize to AST
        try:
            query = from_dict(raw_json)
        except Exception as e:
            return ParseResult(
                success=False,
                raw_text=generated_text,
                raw_json=raw_json,
                errors=[f"AST deserialization error: {e}"],
                warnings=warnings,
                provider="gcd",
                model=self._model.model_name,
                latency_ms=int((time.time() - t0) * 1000),
            )

        # 7. Validate
        report = validate_query(query)
        warnings.extend(report.warnings)
        errors.extend(report.errors)

        return ParseResult(
            success=report.ok,
            query=query if report.ok else None,
            raw_text=generated_text,
            raw_json=raw_json,
            warnings=warnings,
            errors=errors,
            provider="gcd",
            model=self._model.model_name,
            latency_ms=int((time.time() - t0) * 1000),
        )


# ---------------------------------------------------------------------------
# Input-dependent grammar narrowing
# ---------------------------------------------------------------------------

# Agent type keywords for grammar narrowing
_VEHICLE_WORDS = {"car", "vehicle", "truck", "bus", "van", "sedan", "suv"}
_PEDESTRIAN_WORDS = {"pedestrian", "person", "walker", "people"}
_CYCLIST_WORDS = {"cyclist", "bike", "bicycle", "biker"}

# Map-aware keywords
_MAP_WORDS = {
    "crosswalk", "sidewalk", "pedwait", "waiting zone", "stop bar",
    "stopbar", "intersection", "zone", "cross",
}


def _extract_grammar_hints(nl_query: str) -> dict:
    """Extract input-dependent grammar narrowing hints from the NL query.

    Following Geng et al. (EMNLP 2023): input-dependent grammars restrict
    the valid output space based on the input, reducing hallucination.

    This narrowing never eliminates the correct parse if it's plausible.
    """
    hints: dict = {}
    words = set(nl_query.lower().split())

    # Determine likely agent types
    has_vehicle = bool(words & _VEHICLE_WORDS)
    has_pedestrian = bool(words & _PEDESTRIAN_WORDS)
    has_cyclist = bool(words & _CYCLIST_WORDS)

    # Build allowed variable names based on detected agent types
    var_names = []
    if has_vehicle or (not has_pedestrian and not has_cyclist):
        var_names.extend(["V1", "V2", "V3"])
    if has_pedestrian:
        var_names.extend(["P1", "P2"])
    if has_cyclist:
        var_names.extend(["C1", "C2"])
    if not var_names:
        var_names = ["V1", "V2", "P1", "C1"]

    hints["allowed_var_names"] = var_names

    return hints
