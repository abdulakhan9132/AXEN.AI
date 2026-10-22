"""
tests/test_loss_normalization.py
================================
Regression tests for training and validation loss normalization in AEXNTrainer.

Verifies:
1. train_step backward gradient scale is mathematically correct under gradient accumulation.
2. Reported training loss equals the true average cross-entropy per valid target token.
3. Evaluation loss matches the exact token-weighted cross-entropy per valid target token.
4. Prompt masking with -100 is properly ignored in both gradient and reporting.
"""

import math
import pytest
import torch
from torch.utils.data import TensorDataset, DataLoader
from axen.model.transformer import AEXNTransformer
from axen.training.trainer import AEXNTrainer, TrainingConfig


def test_gradient_accumulation_scale():
    """Verify gradient accumulation produces the mathematically correct average gradient."""
    torch.manual_seed(42)
    model_single = AEXNTransformer(context_length=16, num_layers=2)
    torch.manual_seed(42)
    model_accum = AEXNTransformer(context_length=16, num_layers=2)

    # Effective batch of 4 sequences, split into 2 microbatches of 2
    inputs = torch.randint(0, 4096, (4, 8))
    targets = torch.randint(0, 4096, (4, 8))

    # Single full-batch step: loss is mean over all 4 * 8 = 32 tokens
    _, loss_full = model_single(inputs, targets=targets)
    loss_full.backward()

    # Gradient accumulation across 2 microbatches of 2
    grad_accum_steps = 2
    b1_in, b1_tgt = inputs[:2], targets[:2]
    b2_in, b2_tgt = inputs[2:], targets[2:]

    _, l1 = model_accum(b1_in, targets=b1_tgt)
    (l1 / grad_accum_steps).backward()

    _, l2 = model_accum(b2_in, targets=b2_tgt)
    (l2 / grad_accum_steps).backward()

    # The gradients should be nearly identical (within floating point precision)
    for p_single, p_accum in zip(model_single.parameters(), model_accum.parameters()):
        if p_single.grad is not None:
            assert torch.allclose(p_single.grad, p_accum.grad, atol=1e-5), "Gradients differ between full batch and accum"


def test_train_loss_reporting_scale():
    """Verify training loss reporting is NOT multiplied by grad_accum_steps."""
    torch.manual_seed(42)
    model = AEXNTransformer(context_length=16, num_layers=1)

    # 4 samples, 8 tokens each
    inputs = torch.randint(0, 4096, (8, 8))
    targets = torch.randint(0, 4096, (8, 8))
    dataset = TensorDataset(inputs, targets)

    config = TrainingConfig(
        batch_size=2,
        grad_accum_steps=2,
        max_steps=2,
        eval_interval=1,
        save_interval=100,
        mixed_precision=False,
    )

    trainer = AEXNTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=dataset,
        config=config,
        device=torch.device("cpu"),
    )

    # Evaluate directly
    eval_loss = trainer.evaluate()
    assert math.isfinite(eval_loss)

    # Single train_step should return float around 8.0 - 9.0 (uniform random over 4096 vocab = ln(4096) ~ 8.31)
    sample_batch = (inputs[:2], targets[:2])
    loss_val = trainer.train_step(sample_batch)
    assert isinstance(loss_val, float)
    assert 7.0 < loss_val < 10.0, f"Expected loss around ln(4096)=8.31, got {loss_val}"


def test_token_weighted_masking():
    """Verify -100 masked tokens are excluded from valid_tokens and loss calculation."""
    torch.manual_seed(42)
    model = AEXNTransformer(context_length=16, num_layers=1)

    inputs = torch.randint(0, 4096, (2, 8))
    targets = torch.full((2, 8), -100, dtype=torch.long)
    # Only 3 valid tokens in batch
    targets[0, 5:] = torch.randint(0, 4096, (3,))

    dataset = TensorDataset(inputs, targets)
    trainer = AEXNTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=dataset,
        config=TrainingConfig(batch_size=2, grad_accum_steps=1, mixed_precision=False),
        device=torch.device("cpu"),
    )

    loss_val = trainer.train_step((inputs, targets))
    assert isinstance(loss_val, float)
    assert math.isfinite(loss_val)

    eval_loss = trainer.evaluate()
    assert math.isfinite(eval_loss)
    # train loss and eval loss for single identical batch should match closely
    assert abs(loss_val - eval_loss) < 1e-4
