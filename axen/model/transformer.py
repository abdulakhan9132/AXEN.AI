"""
axen/model/transformer.py
=========================
Pure PyTorch Decoder-Only Transformer Architecture for AEXN AI.

Specification:
- VOCAB_SIZE = 4096
- CONTEXT_LENGTH = 256
- NUM_LAYERS = 8
- NUM_HEADS = 8
- EMBED_DIM = 512
- FFN_DIM = 2048
"""

import math
from pathlib import Path
from typing import Optional, Tuple, Union, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 4096
CONTEXT_LENGTH = 256
NUM_LAYERS = 8
NUM_HEADS = 8
EMBED_DIM = 512
FFN_DIM = 2048


class CausalSelfAttention(nn.Module):
    """Causal Multi-Head Self-Attention."""

    def __init__(self, embed_dim: int = EMBED_DIM, num_heads: int = NUM_HEADS, max_seq_len: int = CONTEXT_LENGTH):
        super().__init__()
        assert embed_dim % num_heads == 0, f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

        # Causal mask: upper triangular masked with -infinity (non-persistent buffer)
        causal_mask = torch.triu(torch.full((max_seq_len, max_seq_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        # Linear projections and reshape to (batch, heads, seq, head_dim)
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Apply causal mask for the current sequence length
        c_mask = self.causal_mask[:seq_len, :seq_len]
        scores = scores + c_mask

        # Apply external padding attention mask if provided
        if attention_mask is not None:
            # attention_mask: (batch_size, seq_len) -> (batch_size, 1, 1, seq_len)
            if attention_mask.dim() == 2:
                attn_bias = (1.0 - attention_mask[:, None, None, :]) * -1e9
                scores = scores + attn_bias
            elif attention_mask.dim() == 4:
                scores = scores + attention_mask

        weights = F.softmax(scores, dim=-1)
        context = torch.matmul(weights, v)  # (batch, heads, seq, head_dim)

        # Concatenate heads and project out
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        return self.out_proj(context)


class FeedForward(nn.Module):
    """Position-wise Feed-Forward Network."""

    def __init__(self, embed_dim: int = EMBED_DIM, ffn_dim: int = FFN_DIM):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, ffn_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(ffn_dim, embed_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Single Transformer Decoder Block with Pre-LayerNorm & Residual Connections."""

    def __init__(self, embed_dim: int = EMBED_DIM, num_heads: int = NUM_HEADS, ffn_dim: int = FFN_DIM, max_seq_len: int = CONTEXT_LENGTH):
        super().__init__()
        self.attn = CausalSelfAttention(embed_dim, num_heads, max_seq_len)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ffn = FeedForward(embed_dim, ffn_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Pre-LN residual attention
        x = x + self.attn(self.ln1(x), attention_mask=attention_mask)
        # Pre-LN residual feed-forward
        x = x + self.ffn(self.ln2(x))
        return x


class AEXNTransformer(nn.Module):
    """
    Native Decoder-Only Transformer LM.
    
    Vocabulary: 4096 tokens
    Context length: 256 tokens
    Layers: 8
    Heads: 8
    Embedding dimension: 512
    Feed-forward dimension: 2048
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        context_length: int = CONTEXT_LENGTH,
        num_layers: int = NUM_LAYERS,
        num_heads: int = NUM_HEADS,
        embed_dim: int = EMBED_DIM,
        ffn_dim: int = FFN_DIM,
        bias: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.ffn_dim = ffn_dim

        # Token & Learned Position Embeddings
        self.token_embeddings = nn.Embedding(vocab_size, embed_dim)
        self.position_embeddings = nn.Embedding(context_length, embed_dim)

        # Transformer Blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ffn_dim, context_length)
            for _ in range(num_layers)
        ])

        # Final LayerNorm & Language Model Head (bias=True gives exact 29,549,568 params)
        self.ln_final = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=bias)

        # Initialize weights with standard normal (std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def get_num_params(self, non_embedding: bool = False) -> int:
        """Return total number of parameters."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.position_embeddings.weight.numel()
        return n_params

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            input_ids: Tensor of token ids of shape (batch_size, seq_len)
            targets: Optional ground-truth token ids of shape (batch_size, seq_len)
            attention_mask: Optional padding mask
            
        Returns:
            logits: (batch_size, seq_len, vocab_size)
            loss: scalar CrossEntropyLoss if targets provided, else None
        """
        device = input_ids.device
        batch_size, seq_len = input_ids.shape

        if seq_len > self.context_length:
            raise ValueError(f"Sequence length {seq_len} exceeds context length {self.context_length}")

        positions = torch.arange(0, seq_len, dtype=torch.long, device=device).unsqueeze(0)
        tok_emb = self.token_embeddings(input_ids)
        pos_emb = self.position_embeddings(positions)
        x = tok_emb + pos_emb

        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)

        x = self.ln_final(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # Shift targets or compute loss on aligned targets (ignoring -100)
            loss = F.cross_entropy(
                logits.view(-1, self.vocab_size),
                targets.view(-1),
                ignore_index=-100,
            )

        return logits, loss

    def load_weights(
        self,
        checkpoint_path: Union[str, Path],
        map_location: str = "cpu",
        strict: bool = True,
    ) -> Dict[str, Any]:
        """
        Load weights from checkpoint file, automatically detecting and remapping historical keys.
        Supports both historical checkpoints (transformer.layers...) and new format.
        """
        ckpt = torch.load(str(checkpoint_path), map_location=map_location, weights_only=False)
        state_dict = ckpt.get("model_state", ckpt.get("state_dict", ckpt))
        if any(k.startswith("transformer.") for k in state_dict.keys()):
            state_dict = remap_checkpoint_keys(state_dict)
        self.load_state_dict(state_dict, strict=strict)
        return ckpt


def remap_checkpoint_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Remap historical AEXN-GPT checkpoint keys to current module names."""
    new_state = {}
    for k, v in state_dict.items():
        nk = k
        if nk == "transformer.token_embedding.weight":
            nk = "token_embeddings.weight"
        elif nk == "transformer.positional_embedding.weight":
            nk = "position_embeddings.weight"
        elif nk == "transformer.norm.weight":
            nk = "ln_final.weight"
        elif nk == "transformer.norm.bias":
            nk = "ln_final.bias"
        elif nk.startswith("transformer.layers."):
            parts = nk.split(".")
            layer_idx = parts[2]
            rest = ".".join(parts[3:])
            if rest.startswith("self_attention."):
                rest = rest.replace("self_attention.", "attn.")
            elif rest.startswith("norm1."):
                rest = rest.replace("norm1.", "ln1.")
            elif rest.startswith("norm2."):
                rest = rest.replace("norm2.", "ln2.")
            elif rest.startswith("ff.0."):
                rest = rest.replace("ff.0.", "ffn.fc1.")
            elif rest.startswith("ff.3."):
                rest = rest.replace("ff.3.", "ffn.fc2.")
            nk = f"blocks.{layer_idx}.{rest}"
        new_state[nk] = v
    return new_state
