"""HuggingFace LogitsProcessor for grammar-constrained decoding.

Integrates the grammar state machine with HuggingFace's generation
framework by masking logits at each decoding step.
"""

from __future__ import annotations

from typing import Optional

import torch

from intent2query.gcd.dsl_grammar import GrammarState
from intent2query.gcd.token_masking import TokenMaskComputer


class GrammarLogitsProcessor:
    """Masks logits to enforce DSL grammar constraints during generation.

    At each decoding step:
    1. Compute valid tokens from grammar state
    2. Set logits of invalid tokens to -inf
    3. After token selection, advance grammar state with token's bytes
    """

    def __init__(
        self,
        grammar_state: GrammarState,
        mask_computer: TokenMaskComputer,
        tokenizer,
    ) -> None:
        self._state = grammar_state
        self._mask = mask_computer
        self._tokenizer = tokenizer
        # Diagnostics
        self.steps: int = 0
        self.forced_steps: int = 0
        self.total_valid_tokens: int = 0
        self.grammar_complete: bool = False

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        """Apply grammar mask to logits. Called by HuggingFace generate()."""
        if self.grammar_complete:
            # Grammar done: only allow EOS
            eos_id = self._tokenizer.eos_token_id
            mask = torch.full_like(scores, float("-inf"))
            if eos_id is not None:
                mask[:, eos_id] = scores[:, eos_id]
            return mask

        # Compute valid token mask
        valid_mask = self._mask.compute_mask(self._state, device=scores.device)
        n_valid = valid_mask.sum().item()

        # Diagnostics
        self.steps += 1
        self.total_valid_tokens += n_valid
        if n_valid == 1:
            self.forced_steps += 1

        if n_valid == 0:
            # No valid tokens — allow EOS to end gracefully
            eos_id = self._tokenizer.eos_token_id
            if eos_id is not None:
                valid_mask[eos_id] = True

        # Mask invalid tokens
        scores = scores.clone()
        scores[:, ~valid_mask] = float("-inf")
        return scores

    def update_state(self, token_id: int) -> None:
        """Advance grammar state after a token is selected.

        Must be called after each generated token to keep the grammar
        state in sync with the generated sequence.

        Uses the same token->bytes mapping as the mask computer to
        ensure consistency. Single-token decode can produce replacement
        characters; we use the precomputed bytes instead.
        """
        if self.grammar_complete:
            return

        if token_id == self._tokenizer.eos_token_id:
            self.grammar_complete = True
            return

        # Use the mask computer's precomputed bytes for this token
        # (consistent with what was validated during mask computation)
        if token_id < len(self._mask._token_bytes):
            token_bytes = self._mask._token_bytes[token_id]
        else:
            token_bytes = b""

        for b in token_bytes:
            if self._state.is_complete():
                self.grammar_complete = True
                return
            try:
                self._state.feed_byte(b)
            except (ValueError, KeyError, IndexError):
                # Grammar rejected this byte — shouldn't happen if mask was correct
                self.grammar_complete = True
                return

        if self._state.is_complete():
            self.grammar_complete = True

    @property
    def diagnostics(self) -> dict:
        return {
            "steps": self.steps,
            "forced_steps": self.forced_steps,
            "avg_valid_tokens": (
                self.total_valid_tokens / max(self.steps, 1)
            ),
            "grammar_complete": self.grammar_complete,
        }
