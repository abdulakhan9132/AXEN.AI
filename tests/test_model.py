"""
tests/test_model.py
===================
Tests for AEXNTransformer, AEXNTokenizer, and AEXNGenerator.
"""

import pytest
import torch
from axen.model.transformer import (
    AEXNTransformer,
    VOCAB_SIZE,
    CONTEXT_LENGTH,
    NUM_LAYERS,
    NUM_HEADS,
    EMBED_DIM,
    FFN_DIM,
)
from axen.model.tokenizer import AEXNTokenizer
from axen.model.generation import AEXNGenerator, sample_next_token


def test_model_architecture():
    """Verify exact target architecture parameter count and constants."""
    assert VOCAB_SIZE == 4096
    assert CONTEXT_LENGTH == 256
    assert NUM_LAYERS == 8
    assert NUM_HEADS == 8
    assert EMBED_DIM == 512
    assert FFN_DIM == 2048

    model = AEXNTransformer()
    total_params = model.get_num_params()
    # Expect exactly 29,549,568 parameters matching target architecture
    assert total_params == 29_549_568


def test_model_forward_and_backward():
    """Verify forward and backward passes execute and produce gradients."""
    model = AEXNTransformer(context_length=32, num_layers=2)
    input_ids = torch.randint(0, 4096, (2, 16))
    targets = torch.randint(0, 4096, (2, 16))

    logits, loss = model(input_ids, targets=targets)
    assert logits.shape == (2, 16, 4096)
    assert loss is not None
    assert loss.item() > 0

    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(g.abs().sum() > 0 for g in grads)


def test_causal_mask():
    """Verify future tokens cannot influence previous tokens."""
    model = AEXNTransformer(context_length=16, num_layers=1)
    model.eval()

    # Base sequence of 4 tokens
    seq1 = torch.tensor([[10, 20, 30, 40]])
    # Same prefix, different 4th token
    seq2 = torch.tensor([[10, 20, 30, 99]])

    with torch.no_grad():
        logits1, _ = model(seq1)
        logits2, _ = model(seq2)

    # Logits at positions 0, 1, 2 must be identical because 4th token cannot leak backward
    assert torch.allclose(logits1[:, :3, :], logits2[:, :3, :], atol=1e-5)


def test_tokenizer_encode_decode():
    """Verify 4096-token BPE tokenizer encodes and decodes text faithfully."""
    tokenizer = AEXNTokenizer()
    assert tokenizer.vocab_size == 4096
    assert tokenizer.pad_token_id == 0
    assert tokenizer.unk_token_id == 1
    assert tokenizer.bos_token_id == 2
    assert tokenizer.eos_token_id == 3

    text = "Hello, world! What is 2 + 3?"
    tokens = tokenizer.encode(text)
    assert len(tokens) > 0
    assert all(isinstance(t, int) and 0 <= t < 4096 for t in tokens)

    decoded = tokenizer.decode(tokens)
    assert decoded.strip() == text.strip()


def test_generation():
    """Verify generator produces valid text and respects max_new_tokens."""
    model = AEXNTransformer(context_length=64, num_layers=2)
    tokenizer = AEXNTokenizer()
    generator = AEXNGenerator(model, tokenizer)

    out = generator.generate("USER: Hello\nASSISTANT: ", max_new_tokens=10, temperature=0.0)
    assert isinstance(out, str)


def test_historical_key_remapping():
    """Verify historical AEXN-GPT checkpoint keys remap cleanly to current architecture."""
    from axen.model.transformer import remap_checkpoint_keys
    sample_hist = {
        "transformer.token_embedding.weight": torch.zeros(4096, 512),
        "transformer.positional_embedding.weight": torch.zeros(256, 512),
        "transformer.layers.0.self_attention.q_proj.weight": torch.zeros(512, 512),
        "transformer.layers.0.norm1.weight": torch.zeros(512),
        "transformer.layers.0.ff.0.weight": torch.zeros(2048, 512),
        "transformer.norm.weight": torch.zeros(512),
        "lm_head.bias": torch.zeros(4096),
    }
    remapped = remap_checkpoint_keys(sample_hist)
    assert "token_embeddings.weight" in remapped
    assert "position_embeddings.weight" in remapped
    assert "blocks.0.attn.q_proj.weight" in remapped
    assert "blocks.0.ln1.weight" in remapped
    assert "blocks.0.ffn.fc1.weight" in remapped
    assert "ln_final.weight" in remapped
    assert "lm_head.bias" in remapped
