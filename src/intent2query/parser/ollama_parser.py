"""Ollama-based NL -> DSL parser.

Uses the Ollama REST API (OpenAI-compatible) for local LLM inference.
No grammar-constrained decoding — this is the unconstrained baseline
for fair comparison with GCD.
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional

from intent2query.dsl.serializer import from_dict
from intent2query.dsl.validator import validate_query
from intent2query.parser.llm_prompt import build_messages
from intent2query.parser.llm_repair import repair_query_dict
from intent2query.parser.llm_schema import extract_json, normalize_query_dict
from intent2query.parser.parser_interface import ParseResult


class OllamaParser:
    """Local LLM parser via Ollama (no grammar constraints).

    Uses Ollama's OpenAI-compatible API for text generation, then
    applies JSON extraction, normalization, and repair.
    """

    def __init__(
        self,
        *,
        model: str = "qwen2.5:0.5b",
        base_url: str = "http://localhost:11434/v1",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        repair: bool = True,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._repair = repair
        self._client = None

    def _ensure_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(
                api_key="ollama",  # Ollama doesn't need a real key
                base_url=self.base_url,
            )
        return self._client

    def parse(self, nl_query: str) -> ParseResult:
        t0 = time.time()
        warnings: list[str] = []
        errors: list[str] = []

        # 1. Call Ollama via OpenAI-compatible API
        messages = build_messages(nl_query)
        try:
            client = self._ensure_client()
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout,
            )
            raw_text = response.choices[0].message.content or ""
        except Exception as e:
            return ParseResult(
                success=False, errors=[f"Ollama error: {e}"],
                provider="ollama", model=self.model,
                latency_ms=int((time.time() - t0) * 1000),
            )

        # 2. Extract JSON
        raw_json = extract_json(raw_text)
        if raw_json is None:
            return ParseResult(
                success=False, raw_text=raw_text[:500],
                errors=["No valid JSON in response"],
                provider="ollama", model=self.model,
                latency_ms=int((time.time() - t0) * 1000),
            )

        # 3. Normalize + repair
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
                errors=[f"Normalize/repair error: {e}"],
                provider="ollama", model=self.model,
                latency_ms=int((time.time() - t0) * 1000),
            )

        # 4. Deserialize + validate
        try:
            query = from_dict(normalized)
        except Exception as e:
            return ParseResult(
                success=False, raw_json=normalized, repaired=repaired,
                errors=[f"Deserialization: {e}"], warnings=warnings,
                provider="ollama", model=self.model,
                latency_ms=int((time.time() - t0) * 1000),
            )

        report = validate_query(query)
        warnings.extend(report.warnings)
        errors.extend(report.errors)

        return ParseResult(
            success=report.ok,
            query=query if report.ok else None,
            raw_text=raw_text[:500], raw_json=normalized,
            repaired=repaired, warnings=warnings, errors=errors,
            provider="ollama", model=self.model,
            latency_ms=int((time.time() - t0) * 1000),
        )
