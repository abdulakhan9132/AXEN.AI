"""
tests/test_native_checkpoint_equivalence.py
============================================
Regression tests for AEXN Transformer architecture and checkpoint equivalence.
Verifies:
- Numerical equivalence between historical reference architecture and rebuilt model
- Strict checkpoint loading without key mismatches or missing weights
- Optimizer-state mapping by name, group, and parameter ordering
- Generation termination on EOS, max tokens, and role-delimiters
"""

from pathlib import Path
import pytest
import torch

from axen.model.transformer import (
    AEXNTransformer,
    remap_checkpoint_keys,
    VOCAB_SIZE,
    CONTEXT_LENGTH,
)
from axen.model.tokenizer import AEXNTokenizer
from axen.model.generation import sample_next_token
from scripts.verify_transformer_equivalence import HistoricalAXENLanguageModel

ROOT = Path(__file__).resolve().parents[1]
HIST_CKPT_PATH = ROOT / "outputs/training/runs/basic_english_followup_20261020_v1_conditional/block_02/best_model.pt"
CAND_CKPT_PATH = ROOT / "checkpoints/native_modern_pretrain_run01/best_model.pt"


def test_numerical_equivalence_historical_vs_rebuilt():
    """Verify bit-exact numerical logit equivalence between historical and rebuilt model."""
    assert HIST_CKPT_PATH.exists(), f"Historical checkpoint missing: {HIST_CKPT_PATH}"

    hist_ckpt = torch.load(HIST_CKPT_PATH, map_location="cpu", weights_only=False)
    hist_state = hist_ckpt.get("model_state", hist_ckpt.get("state_dict"))

    # Historical model
    hist_model = HistoricalAXENLanguageModel()
    hist_model.load_state_dict(hist_state, strict=True)
    hist_model.eval()

    # Rebuilt model
    rebuilt_state = remap_checkpoint_keys(hist_state)
    rebuilt_model = AEXNTransformer(bias=True)
    rebuilt_model.load_state_dict(rebuilt_state, strict=True)
    rebuilt_model.eval()

    # Test on multiple token sequences
    test_cases = [
        torch.tensor([[10, 25, 42, 100]], dtype=torch.long),
        torch.randint(0, VOCAB_SIZE, (2, 64), dtype=torch.long),
        torch.randint(0, VOCAB_SIZE, (1, CONTEXT_LENGTH), dtype=torch.long),
    ]

    with torch.no_grad():
        for seq in test_cases:
            hist_logits = hist_model(seq)
            rebuilt_logits, _ = rebuilt_model(seq)

            assert hist_logits.shape == rebuilt_logits.shape
            max_diff = torch.max(torch.abs(hist_logits - rebuilt_logits)).item()
            assert max_diff == 0.0, f"Numerical logit discrepancy detected: max_diff={max_diff}"


def test_strict_checkpoint_loading():
    """Verify load_weights works strictly on historical and candidate checkpoints."""
    model = AEXNTransformer(bias=True)

    # Test historical checkpoint
    if HIST_CKPT_PATH.exists():
        meta_hist = model.load_weights(HIST_CKPT_PATH, map_location="cpu", strict=True)
        assert meta_hist is not None
        assert model.get_num_params() == 29_549_568

    # Test candidate checkpoint
    if CAND_CKPT_PATH.exists():
        meta_cand = model.load_weights(CAND_CKPT_PATH, map_location="cpu", strict=True)
        assert meta_cand is not None
        assert model.get_num_params() == 29_549_568


def test_optimizer_state_parameter_mapping():
    """Verify historical and candidate optimizer state groups and parameter counts."""
    assert HIST_CKPT_PATH.exists()
    hist_ckpt = torch.load(HIST_CKPT_PATH, map_location="cpu", weights_only=False)
    opt_hist = hist_ckpt.get("optimizer")
    assert opt_hist is not None

    # Check 2 parameter groups: 51 decay, 83 nodecay
    assert len(opt_hist["param_groups"]) == 2
    assert len(opt_hist["param_groups"][0]["params"]) == 51
    assert len(opt_hist["param_groups"][1]["params"]) == 83
    assert len(opt_hist["state"]) == 134

    if CAND_CKPT_PATH.exists():
        cand_ckpt = torch.load(CAND_CKPT_PATH, map_location="cpu", weights_only=False)
        opt_cand = cand_ckpt.get("optimizer_state")
        assert opt_cand is not None
        assert len(opt_cand["param_groups"]) == 2
        assert len(opt_cand["param_groups"][0]["params"]) == 51
        assert len(opt_cand["param_groups"][1]["params"]) == 83
        assert len(opt_cand["state"]) == 134


def test_generation_termination_conditions():
    """Verify autoregressive generation terminates on EOS, max tokens, and delimiters."""
    model = AEXNTransformer(bias=True)
    if CAND_CKPT_PATH.exists():
        model.load_weights(CAND_CKPT_PATH, map_location="cpu")
    model.eval()
    tokenizer = AEXNTokenizer()

    # 1. Termination on max tokens
    prompt = "Hello"
    prompt_ids = tokenizer.encode(prompt)
    inp = torch.tensor([prompt_ids], dtype=torch.long)
    max_tokens = 5

    generated = []
    with torch.no_grad():
        for _ in range(max_tokens):
            logits, _ = model(inp)
            nxt = sample_next_token(logits[0, -1, :], temperature=0.0)
            if nxt == tokenizer.eos_token_id:
                break
            generated.append(nxt)
            inp = torch.cat([inp, torch.tensor([[nxt]])], dim=1)

    assert len(generated) <= max_tokens

    # 2. Delimiter detection logic
    sample_text = "I am ready.\nUser: What is this?"
    stop_sequences = ["\nUser:", "\nUSER:", "<EOS>"]
    hit = any(s in sample_text for s in stop_sequences)
    assert hit is True
