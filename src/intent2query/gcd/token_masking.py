"""Token mask computation for grammar-constrained decoding.

Maps character-level grammar constraints to token-level masks by
simulating the grammar state machine forward for each candidate token.

Following Geng et al. (EMNLP 2023): grammar constraints must be adapted
to the tokenizer since character-level and token-level grammars diverge.
We test each token by cloning the grammar state and feeding the token's
decoded bytes, checking if all bytes are accepted.

Optimization: first-byte filtering prunes tokens whose first byte is
not in the valid set, avoiding full simulation for most tokens.
"""

from __future__ import annotations

from typing import Optional

import torch

from intent2query.gcd.dsl_grammar import GrammarState


class TokenMaskComputer:
    """Computes token-level masks from grammar state.

    Precomputes per-token byte sequences from the tokenizer vocabulary
    for efficient mask computation during decoding.
    """

    def __init__(self, tokenizer, model_vocab_size: Optional[int] = None) -> None:
        self._tokenizer = tokenizer
        # Use model's actual vocab size if provided (may be > tokenizer.vocab_size
        # due to padding or extra tokens)
        self._tokenizer_vocab = tokenizer.vocab_size
        self._vocab_size = model_vocab_size or tokenizer.vocab_size
        # Precompute token -> bytes mapping
        self._token_bytes: list[bytes] = []
        self._first_byte: list[int] = []  # first byte of each token (-1 if empty)
        self._build_vocab_cache()

    def _build_vocab_cache(self) -> None:
        """Build mapping from token IDs to their byte representations."""
        self._token_bytes = []
        self._first_byte = []
        for tid in range(self._vocab_size):
            try:
                text = self._tokenizer.decode([tid])
                raw = text.encode("utf-8", errors="replace")
            except Exception:
                raw = b""
            self._token_bytes.append(raw)
            self._first_byte.append(raw[0] if raw else -1)
        # Extra slots beyond tokenizer vocab get empty bytes (always masked out)
        while len(self._token_bytes) < self._vocab_size:
            self._token_bytes.append(b"")
            self._first_byte.append(-1)

    def compute_mask(
        self,
        state: GrammarState,
        device: Optional[torch.device] = None,
    ) -> torch.BoolTensor:
        """Compute a boolean mask over the vocabulary.

        Returns a tensor of shape (vocab_size,) where True means
        the token is a valid continuation from the current grammar state.
        """
        valid_first_bytes = state.valid_next_bytes()
        mask = torch.zeros(self._vocab_size, dtype=torch.bool, device=device)

        if not valid_first_bytes:
            return mask

        # Check each token
        for tid in range(self._vocab_size):
            token_bytes = self._token_bytes[tid]
            if not token_bytes:
                continue
            # First-byte filter: skip tokens whose first byte is not valid
            if token_bytes[0] not in valid_first_bytes:
                continue
            # Full simulation: clone state and try feeding all bytes
            if self._is_token_valid(state, token_bytes):
                mask[tid] = True

        return mask

    def _is_token_valid(self, state: GrammarState, token_bytes: bytes) -> bool:
        """Check if feeding all bytes of a token keeps the grammar valid."""
        clone = state.clone()
        try:
            for b in token_bytes:
                if clone.is_complete():
                    # Token extends past grammar completion
                    return False
                clone.feed_byte(b)
            return True
        except (ValueError, IndexError, KeyError):
            return False

    def count_valid(self, state: GrammarState) -> int:
        """Count valid tokens (for diagnostics)."""
        valid_first = state.valid_next_bytes()
        count = 0
        for tid in range(self._vocab_size):
            token_bytes = self._token_bytes[tid]
            if not token_bytes or token_bytes[0] not in valid_first:
                continue
            if self._is_token_valid(state, token_bytes):
                count += 1
        return count

    def is_forced(self, state: GrammarState) -> Optional[int]:
        """If exactly one token is valid, return its ID (forced token).

        Returns None if multiple tokens are valid or zero are valid.
        This implements the optimization from Baranowski & Hochgeschwender (2021):
        'if only one token is valid, do not query the model for that step'.
        """
        valid_first = state.valid_next_bytes()
        if not valid_first:
            return None

        found_tid: Optional[int] = None
        for tid in range(self._vocab_size):
            token_bytes = self._token_bytes[tid]
            if not token_bytes or token_bytes[0] not in valid_first:
                continue
            if self._is_token_valid(state, token_bytes):
                if found_tid is not None:
                    return None  # More than one valid token
                found_tid = tid
        return found_tid
