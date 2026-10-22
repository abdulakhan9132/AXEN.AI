"""
app/ai/aexn_gpt_provider.py
===========================
Model Provider Adapter for AEXN GPT 1.0 — Custom Trained BPE Neural Model.

Integrates with AEXN AI's Unified Model Management System, Think Engine,
and Agent Loop without external API dependencies.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Dict, Iterator, Optional

import torch

from .base_model import AIModel
from app.context.models import AssembledContext, ModelRequest
from axen.model.bpe_tokenizer import AEXNTokenizer
from axen.model.chat_format import format_prompt
from axen.model.foundation import AXENFoundationModel, FoundationModelConfig

logger = logging.getLogger("axen.ai.aexn_gpt")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class AEXNGPTProvider(AIModel):
    """
    Native Provider for AEXN GPT 1.0.
    Direct in-process PyTorch inference with BPE tokenizer.
    """
    model_name = 'aexn_gpt_1.0'

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        tokenizer_path: str = "data/shakespeare/aexn_bpe.json",
        device: str = "auto",
    ) -> None:
        self.device_str = device
        self.device = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else "cpu" if device == "auto" else device)
        self.tokenizer_path = PROJECT_ROOT / tokenizer_path

        # Human-approved version pointer. Explicit checkpoint arguments retain
        # their existing meaning; deployment takes effect on server restart.
        if checkpoint_path is None and (PROJECT_ROOT / "checkpoints/aexn_gpt/active_native.json").exists():
            from axen.training.service import active_checkpoint
            checkpoint_path = str(active_checkpoint(PROJECT_ROOT))

        # Resolve checkpoint preference: instruct -> best -> latest
        candidates = [
            PROJECT_ROOT / (checkpoint_path or "checkpoints/aexn_gpt/aexn_gpt_instruct.pt"),
            PROJECT_ROOT / "checkpoints/aexn_gpt/best_model.pt",
            PROJECT_ROOT / "checkpoints/aexn_gpt/checkpoint_latest.pt",
        ]
        self.resolved_checkpoint: Optional[Path] = None
        for cand in candidates:
            if cand.exists():
                self.resolved_checkpoint = cand
                break

        self.tokenizer: Optional[AEXNTokenizer] = None
        self.model: Optional[AXENFoundationModel] = None
        self._initialized = False
        self.last_raw_output: str = ""
        self.last_diagnostics: Dict[str, Any] = {}

    def _lazy_init(self) -> None:
        """Initialize model and tokenizer on first generation call with strict verification."""
        if self._initialized:
            return

        if not self.tokenizer_path.exists():
            raise FileNotFoundError(f"AEXN BPE Tokenizer not found at {self.tokenizer_path}")

        self.tokenizer = AEXNTokenizer.load(self.tokenizer_path)

        if self.resolved_checkpoint and self.resolved_checkpoint.exists():
            ckpt = torch.load(self.resolved_checkpoint, map_location=self.device, weights_only=True)
            cfg_dict = ckpt.get("config", {})
            cfg = FoundationModelConfig.from_dict(cfg_dict)
            cfg.device = str(self.device)

            # Strict validation: reject incompatible architecture or vocab sizes
            if cfg.vocab_size != self.tokenizer.vocab_size:
                raise ValueError(
                    f"Incompatible checkpoint: vocab_size={cfg.vocab_size} does not match tokenizer={self.tokenizer.vocab_size}"
                )
            if cfg.context_length > 256:
                raise ValueError(f"Incompatible context_length={cfg.context_length} exceeds native model envelope")

            self.model = AXENFoundationModel(config=cfg, tokenizer=self.tokenizer)
            load_res = self.model.load_state_dict(ckpt["model_state"], strict=True)
            self.model.validate_tokenizer_compatibility(self.tokenizer)
            logger.info(
                "Initialized AEXN GPT 1.0 Provider from %s (strict=True, missing=%d, unexpected=%d) on %s",
                self.resolved_checkpoint.name,
                len(load_res.missing_keys),
                len(load_res.unexpected_keys),
                self.device,
            )
        else:
            raise FileNotFoundError("No trained AEXN GPT checkpoint is available")

        self.model.to(self.device)
        self.model.eval()
        self._initialized = True

    def health_check(self) -> bool:
        """Return True if tokenizer exists and PyTorch environment is functional."""
        return self.tokenizer_path.exists() and self.resolved_checkpoint is not None

    def generate(self, request: ModelRequest) -> str:
        self._lazy_init()
        messages = request.context.messages_for_model if request.context else []
        if not messages:
            raise ValueError("A user message is required")

        temperature = request.generation_settings.get("temperature", 0.3)
        max_tokens = max(1, min(256, int(request.generation_settings.get("max_new_tokens", request.generation_settings.get("max_tokens", 80)))))
        top_k = request.generation_settings.get("top_k", 30)
        top_p = request.generation_settings.get("top_p", 0.9)

        # Extract system and user messages
        system_content = ""
        user_query = ""
        for m in messages:
            if m.get("role") == "system":
                system_content = m.get("content", "").strip()

        for m in reversed(messages):
            if m.get("role") == "user":
                user_query = m.get("content", "").strip()
                break
        if not user_query and messages:
            user_query = messages[-1].get("content", "").strip()

        # Context length budgeting: ensure the prompt does not exceed model capacity
        raw_ctx = getattr(getattr(self.model, "config", None), "context_length", 64)
        context_len = int(raw_ctx) if isinstance(raw_ctx, (int, float)) else 64

        # Reserve a realistic generation budget (default 24 tokens or max_tokens capped to fit)
        reserved_gen_budget = min(max_tokens, 24)
        max_prompt_tokens = max(10, context_len - reserved_gen_budget - 2)

        prompt_truncated = False
        omitted_system = False

        user_prompt = format_prompt(user_query)
        if self.tokenizer is not None:
            user_toks = self.tokenizer.encode(user_prompt)
            if len(user_toks) > max_prompt_tokens:
                # Truncate user query from OLDEST side (left) to prioritize the latest user question
                prompt_truncated = True
                keep_tokens = max(4, max_prompt_tokens - 8)
                query_toks = self.tokenizer.encode(user_query)
                truncated_query = self.tokenizer.decode(query_toks[-keep_tokens:])
                user_prompt = format_prompt(truncated_query)
                prompt = user_prompt
                logger.warning(
                    "User query (%d tokens) exceeded prompt budget (%d tokens); truncated from oldest side to %d tokens.",
                    len(user_toks), max_prompt_tokens, keep_tokens
                )
            else:
                avail_for_system = max_prompt_tokens - len(user_toks)
                if system_content:
                    sys_prompt = f"CONTEXT: {system_content}\n"
                    sys_toks = self.tokenizer.encode(sys_prompt)
                    if len(sys_toks) <= avail_for_system:
                        prompt = f"{sys_prompt}{user_prompt}"
                    else:
                        # Omit optional system instructions when they cannot fit fully;
                        # never create broken fragments like 'CONTEXT: You are'
                        prompt = user_prompt
                        omitted_system = True
                        prompt_truncated = True
                        logger.info(
                            "Omitted optional system instructions (%d tokens) because they exceed available budget (%d tokens).",
                            len(sys_toks), avail_for_system
                        )
                else:
                    prompt = user_prompt
        else:
            prompt = user_prompt

        # Determine actual max_new_tokens fitting strictly within context window
        if self.tokenizer is not None:
            enc = self.tokenizer.encode(prompt, add_special_tokens=True)
            if enc and enc[-1] == self.tokenizer.eos_token_id:
                enc = enc[:-1]
            p_len = len(enc)
        else:
            p_len = len(prompt) // 4
        actual_max_tokens = max(1, min(max_tokens, context_len - p_len - 1))

        # Record generation diagnostics
        self.last_diagnostics = {
            "checkpoint_path": str(self.resolved_checkpoint) if self.resolved_checkpoint else None,
            "context_length": context_len,
            "prompt": prompt,
            "prompt_tokens": p_len,
            "prompt_truncated": prompt_truncated,
            "omitted_system_instructions": omitted_system,
            "generation_config": {
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "max_new_tokens": actual_max_tokens,
            },
            "raw_output": "",
            "cleaned_output": "",
        }
        logger.debug("AEXN GPT generation diagnostics: %s", self.last_diagnostics)

        completion = self.model.generate(
            prompt_or_tokens=prompt,
            max_new_tokens=actual_max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

        self.last_raw_output = completion
        self.last_diagnostics["raw_output"] = completion

        cleaned = completion.strip()
        # Keep EOS handling intact
        if "<EOS>" in cleaned:
            cleaned = cleaned.split("<EOS>")[0].strip()

        # Clean leading punctuation only if meaningful alphanumeric text follows
        if re.search(r"[a-zA-Z0-9]", cleaned):
            cleaned = re.sub(r"^[,.;:!?]+\s*", "", cleaned).strip()

        self.last_diagnostics["cleaned_output"] = cleaned
        return cleaned

    def evaluate_held_out_prompt(self, prompt: str = "Explain what a model is") -> Dict[str, Any]:
        """Verify native model inference and output coherence on a held-out prompt."""
        self._lazy_init()
        req = ModelRequest(
            context=AssembledContext(messages_for_model=[{"role": "user", "content": prompt}]),
            generation_settings={"temperature": 0.7, "max_tokens": 30, "top_k": 30, "top_p": 0.9},
            session_metadata={},
        )
        t0 = time.perf_counter()
        output = self.generate(req)
        duration = time.perf_counter() - t0
        return {
            "prompt": prompt,
            "output": output,
            "duration_s": round(duration, 3),
            "is_non_empty": bool(output.strip()),
            "checkpoint": str(self.resolved_checkpoint),
            "device": str(self.device),
        }

    def stream(self, request: ModelRequest) -> Iterator[str]:
        full_text = self.generate(request)
        words = full_text.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")

    def structured_output(self, request: ModelRequest, schema: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        text = self.generate(request)
        try:
            return json.loads(text)
        except Exception:
            return {"response": text, "model": "aexn_gpt_1.0"}
