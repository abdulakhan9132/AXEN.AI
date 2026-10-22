"""
axen/model/generation.py
========================
Autoregressive Text Generation for AEXN Transformer.

Features:
- Greedy decoding
- Temperature scaling
- Top-k filtering
- Top-p (nucleus) sampling
- EOS token stopping
- Turn-delimiter stopping ("\nUSER:", "\n\n")
- Context window enforcement (seq_len <= CONTEXT_LENGTH)
- Repetition penalty
"""

from typing import List, Optional, Generator
import torch
import torch.nn.functional as F
from axen.model.transformer import AEXNTransformer, CONTEXT_LENGTH
from axen.model.tokenizer import AEXNTokenizer


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    generated_ids: Optional[List[int]] = None,
) -> int:
    """
    Sample next token from logits with temperature, top-k, top-p and repetition penalty.
    
    Args:
        logits: 1D Tensor of shape (vocab_size,)
        temperature: Float sampling temperature (0.0 for greedy)
        top_k: Keep highest k logits
        top_p: Nucleus cumulative probability threshold
        repetition_penalty: Multiplier penalty on previously seen tokens
        generated_ids: List of recently generated token IDs
    """
    logits = logits.clone()

    # Apply repetition penalty if provided
    if repetition_penalty != 1.0 and generated_ids:
        for prev_id in set(generated_ids[-64:]):  # penalty over recent window
            if logits[prev_id] < 0:
                logits[prev_id] = logits[prev_id] * repetition_penalty
            else:
                logits[prev_id] = logits[prev_id] / repetition_penalty

    # Greedy decoding if temperature is 0 or extremely low
    if temperature <= 1e-4:
        return int(torch.argmax(logits).item())

    # Scale logits by temperature
    logits = logits / temperature

    # Top-k filtering
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        indices_to_remove = logits < torch.topk(logits, k)[0][..., -1, None]
        logits[indices_to_remove] = -float("Inf")

    # Top-p (nucleus) filtering
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift the indices to the right to keep at least the first token above threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[indices_to_remove] = -float("Inf")

    probs = F.softmax(logits, dim=-1)
    # Handle NaN or Inf gracefully
    if torch.isnan(probs).any() or torch.isinf(probs).any():
        return int(torch.argmax(logits).item())

    next_token = torch.multinomial(probs, num_samples=1)
    return int(next_token.item())


class AEXNGenerator:
    """High-level autoregressive generator for AEXNTransformer."""

    def __init__(self, model: AEXNTransformer, tokenizer: AEXNTokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        stop_sequences: Optional[List[str]] = None,
    ) -> str:
        """
        Generate completion for a text prompt.
        """
        self.model.eval()
        token_ids = self.tokenizer.encode(prompt)

        ctx_len = getattr(self.model, "context_length", CONTEXT_LENGTH)
        max_prompt_len = max(1, ctx_len - max_new_tokens) if ctx_len > max_new_tokens else max(1, ctx_len - 4)
        if len(token_ids) > max_prompt_len:
            token_ids = token_ids[-max_prompt_len:]

        generated = list(token_ids)
        input_tensor = torch.tensor([token_ids], dtype=torch.long, device=self.device)

        if stop_sequences is None:
            stop_sequences = ["\nUSER:", "<EOS>", "<pad>"]

        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Ensure input_tensor does not exceed context_length
                if input_tensor.shape[1] >= ctx_len:
                    input_tensor = input_tensor[:, -(ctx_len - 1):]

                logits, _ = self.model(input_tensor)
                next_token_logits = logits[0, -1, :]

                next_token = sample_next_token(
                    logits=next_token_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    generated_ids=generated[len(token_ids):],
                )

                if next_token == self.tokenizer.eos_token_id:
                    break

                generated.append(next_token)
                input_tensor = torch.cat([input_tensor, torch.tensor([[next_token]], device=self.device)], dim=1)

                # Check stop sequences
                curr_text = self.tokenizer.decode(generated[len(token_ids):], skip_special_tokens=True)
                if any(stop_seq in curr_text for stop_seq in stop_sequences):
                    for stop_seq in stop_sequences:
                        if stop_seq in curr_text:
                            curr_text = curr_text.split(stop_seq)[0]
                    return curr_text.strip()

        return self.tokenizer.decode(generated[len(token_ids):], skip_special_tokens=True).strip()

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
    ) -> Generator[str, None, None]:
        """
        Generate tokens one by one as a stream generator.
        """
        self.model.eval()
        token_ids = self.tokenizer.encode(prompt)
        ctx_len = getattr(self.model, "context_length", CONTEXT_LENGTH)
        max_prompt_len = max(1, ctx_len - max_new_tokens) if ctx_len > max_new_tokens else max(1, ctx_len - 4)
        if len(token_ids) > max_prompt_len:
            token_ids = token_ids[-max_prompt_len:]

        input_tensor = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        generated: List[int] = []

        with torch.no_grad():
            for _ in range(max_new_tokens):
                if input_tensor.shape[1] >= ctx_len:
                    input_tensor = input_tensor[:, -(ctx_len - 1):]

                logits, _ = self.model(input_tensor)
                next_token_logits = logits[0, -1, :]

                next_token = sample_next_token(
                    logits=next_token_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    generated_ids=generated,
                )

                if next_token == self.tokenizer.eos_token_id:
                    break

                generated.append(next_token)
                piece = self.tokenizer.decode([next_token], skip_special_tokens=True)
                yield piece

                input_tensor = torch.cat([input_tensor, torch.tensor([[next_token]], device=self.device)], dim=1)
