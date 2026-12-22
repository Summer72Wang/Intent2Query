"""Local HuggingFace model wrapper for grammar-constrained decoding.

Loads a causal LM with logits access for token-level grammar constraints.
Supports any HuggingFace autoregressive model (Qwen2.5, Llama, etc.).

The model is loaded lazily on first use to avoid startup overhead when
not using the GCD parser mode.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Default configuration
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_DEVICE = "cpu"
DEFAULT_DTYPE = "float32"
DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_TEMPERATURE = 0.0


class LocalHFModel:
    """Wrapper around a HuggingFace causal LM for constrained generation.

    Loads model and tokenizer lazily. Supports custom logits processors
    for grammar-constrained decoding.

    Configuration via environment variables:
        GCD_MODEL_NAME: model name/path (default: Qwen/Qwen2.5-1.5B-Instruct)
        GCD_DEVICE: device (default: cpu)
        GCD_DTYPE: float32, float16, bfloat16 (default: float32)
        GCD_MAX_NEW_TOKENS: max tokens to generate (default: 512)
        GCD_TEMPERATURE: sampling temperature (default: 0.0 = greedy)
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> None:
        self.model_name = model_name or os.environ.get("GCD_MODEL_NAME", DEFAULT_MODEL)
        self.device = device or os.environ.get("GCD_DEVICE", DEFAULT_DEVICE)
        self.dtype_str = dtype or os.environ.get("GCD_DTYPE", DEFAULT_DTYPE)
        self.max_new_tokens = max_new_tokens or int(
            os.environ.get("GCD_MAX_NEW_TOKENS", str(DEFAULT_MAX_NEW_TOKENS))
        )
        self.temperature = temperature if temperature is not None else float(
            os.environ.get("GCD_TEMPERATURE", str(DEFAULT_TEMPERATURE))
        )

        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        """Lazy-load model and tokenizer."""
        if self._loaded:
            return

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise ImportError(
                "transformers and torch required for GCD. "
                "Install with: pip install transformers torch"
            )

        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(self.dtype_str, torch.float32)

        logger.info(f"Loading GCD model: {self.model_name} on {self.device} ({self.dtype_str})")
        t0 = time.time()

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch_dtype,
            device_map=self.device if self.device != "cpu" else None,
            trust_remote_code=True,
        )
        if self.device == "cpu":
            self._model = self._model.to("cpu")

        self._model.eval()
        self._loaded = True
        logger.info(f"GCD model loaded in {time.time() - t0:.1f}s")

    @property
    def tokenizer(self):
        self._ensure_loaded()
        return self._tokenizer

    @property
    def model(self):
        self._ensure_loaded()
        return self._model

    def generate_constrained(
        self,
        prompt: str,
        logits_processor,
        max_new_tokens: Optional[int] = None,
    ) -> tuple[str, dict]:
        """Generate text with a custom logits processor for grammar constraints.

        Args:
            prompt: The full prompt text (system + user).
            logits_processor: A GrammarLogitsProcessor instance.
            max_new_tokens: Override max new tokens.

        Returns:
            (generated_text, diagnostics_dict)
        """
        import torch

        self._ensure_loaded()
        max_tokens = max_new_tokens or self.max_new_tokens

        # Tokenize prompt
        inputs = self._tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self._model.device)
        prompt_len = input_ids.shape[1]

        # Custom generation loop for grammar-constrained decoding
        # We use a manual loop instead of model.generate() for precise
        # control over the logits processor and state updates
        generated_ids: list[int] = []
        past_key_values = None

        with torch.no_grad():
            for step in range(max_tokens):
                # Forward pass
                if past_key_values is None:
                    outputs = self._model(
                        input_ids=input_ids,
                        use_cache=True,
                    )
                else:
                    last_token = torch.tensor(
                        [[generated_ids[-1]]], device=self._model.device
                    )
                    outputs = self._model(
                        input_ids=last_token,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )

                past_key_values = outputs.past_key_values
                logits = outputs.logits[:, -1, :]  # (1, vocab_size)

                # Apply grammar constraints
                constrained_logits = logits_processor(input_ids, logits)

                # Temperature scaling
                if self.temperature > 0:
                    constrained_logits = constrained_logits / self.temperature
                    probs = torch.softmax(constrained_logits, dim=-1)
                    token_id = torch.multinomial(probs, 1).item()
                else:
                    # Greedy
                    token_id = constrained_logits.argmax(dim=-1).item()

                # Check EOS
                if token_id == self._tokenizer.eos_token_id:
                    break

                generated_ids.append(token_id)

                # Update grammar state
                logits_processor.update_state(token_id)

                # Check grammar completion
                if logits_processor.grammar_complete:
                    break

        # Decode generated tokens
        generated_text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
        diagnostics = {
            **logits_processor.diagnostics,
            "generated_tokens": len(generated_ids),
            "model": self.model_name,
            "device": self.device,
        }

        return generated_text, diagnostics
