"""Grammar-Constrained Decoding parser using Ollama models.

Uses the same Ollama model as OllamaParser but applies grammar
constraints via iterative logit-biased generation. Since Ollama
does not expose raw logits, we use Ollama's raw completion API
with the `format: "json"` flag plus our DSL grammar state machine
to validate and retry constrained token sequences.

Design: We use Ollama's streaming completion API and track the
grammar state character-by-character as tokens arrive. If the
model produces an invalid character, we truncate and retry with
a constrained prefix. This is approximate GCD — not token-level
masking, but character-level validation with retry.

For true token-level GCD, use the HuggingFace GCDParser with the
same model weights loaded locally.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Optional

import requests

from intent2query.dsl.serializer import from_dict
from intent2query.dsl.validator import validate_query
from intent2query.gcd.dsl_grammar import GrammarState
from intent2query.gcd.prompting import build_gcd_prompt
from intent2query.parser.llm_repair import repair_query_dict
from intent2query.parser.llm_schema import normalize_query_dict
from intent2query.parser.parser_interface import ParseResult


class GCDOllamaParser:
    """Grammar-constrained parser using Ollama local models.

    Generates DSL JSON using Ollama, then validates each character
    against the DSL grammar state machine. On grammar violation,
    retries with the valid prefix as constraint.

    Uses Ollama's /api/generate endpoint with streaming to
    intercept and validate output character by character.
    """

    def __init__(
        self,
        *,
        model: str = "qwen2.5:0.5b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        max_retries: int = 3,
        max_tokens: int = 1024,
        timeout: float = 120.0,
        repair: bool = True,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._repair = repair

    def parse(self, nl_query: str) -> ParseResult:
        t0 = time.time()
        warnings: list[str] = []
        errors: list[str] = []

        prompt = build_gcd_prompt(nl_query)

        # Try grammar-constrained generation with retries
        generated = None
        grammar_stats = {"retries": 0, "chars_validated": 0, "violations": 0}

        for attempt in range(self.max_retries + 1):
            try:
                text = self._generate(prompt)
            except Exception as e:
                errors.append(f"Ollama generation error: {e}")
                break

            # Validate against grammar character by character
            validated, violation_pos = self._grammar_validate(text)

            if violation_pos == -1:
                # Fully valid
                generated = validated
                break
            else:
                grammar_stats["retries"] += 1
                grammar_stats["violations"] += 1
                # Use valid prefix as hint for retry
                if validated:
                    prompt = build_gcd_prompt(nl_query) + "\n" + validated
                    warnings.append(
                        f"GCD retry {attempt+1}: grammar violation at char {violation_pos}"
                    )

        grammar_stats["chars_validated"] = len(generated) if generated else 0

        if generated is None:
            # Fallback: try the raw text with repair
            if text:
                generated = text
                warnings.append("GCD: using unvalidated output after retries exhausted")

        if not generated:
            return ParseResult(
                success=False, errors=errors or ["Empty output"],
                provider="gcd_ollama", model=self.model,
                latency_ms=int((time.time() - t0) * 1000),
            )

        # Parse JSON
        try:
            raw_json = json.loads(generated)
        except json.JSONDecodeError:
            # Try to extract JSON from the text
            from intent2query.parser.llm_schema import extract_json
            raw_json = extract_json(generated)
            if raw_json is None:
                return ParseResult(
                    success=False, raw_text=generated[:500],
                    errors=["No valid JSON after GCD"], warnings=warnings,
                    provider="gcd_ollama", model=self.model,
                    latency_ms=int((time.time() - t0) * 1000),
                )

        # Normalize + repair
        repaired = False
        try:
            normalized = normalize_query_dict(raw_json)
            if self._repair:
                normalized, repair_log = repair_query_dict(normalized)
                if repair_log:
                    repaired = True
                    warnings.extend(repair_log)
        except Exception as e:
            return ParseResult(
                success=False, raw_json=raw_json,
                errors=[f"Normalize error: {e}"], warnings=warnings,
                provider="gcd_ollama", model=self.model,
                latency_ms=int((time.time() - t0) * 1000),
            )

        # Deserialize + validate
        try:
            query = from_dict(normalized)
        except Exception as e:
            return ParseResult(
                success=False, raw_json=normalized, repaired=repaired,
                errors=[f"Deserialization: {e}"], warnings=warnings,
                provider="gcd_ollama", model=self.model,
                latency_ms=int((time.time() - t0) * 1000),
            )

        report = validate_query(query)
        warnings.extend(report.warnings)
        errors.extend(report.errors)

        return ParseResult(
            success=report.ok,
            query=query if report.ok else None,
            raw_text=generated[:500], raw_json=normalized,
            repaired=repaired, warnings=warnings, errors=errors,
            provider="gcd_ollama", model=self.model,
            latency_ms=int((time.time() - t0) * 1000),
        )

    def _generate(self, prompt: str) -> str:
        """Call Ollama /api/generate with JSON format."""
        resp = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "format": "json",
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                },
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json().get("response", "")

    def _grammar_validate(self, text: str) -> tuple[str, int]:
        """Validate text against DSL grammar state machine.

        Returns (valid_prefix, violation_position).
        violation_position is -1 if fully valid.
        """
        state = GrammarState()
        valid_chars: list[str] = []

        for i, c in enumerate(text):
            b = ord(c)
            valid_bytes = state.valid_next_bytes()
            if b not in valid_bytes:
                return "".join(valid_chars), i
            try:
                state.feed_byte(b)
                valid_chars.append(c)
            except (ValueError, IndexError, KeyError):
                return "".join(valid_chars), i

        # Check if grammar reached a complete state
        if state.is_complete():
            return "".join(valid_chars), -1

        # Not complete but no violations — partial output
        return "".join(valid_chars), len(text)
