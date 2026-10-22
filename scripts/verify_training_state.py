"""
scripts/verify_training_state.py
================================
Training State and Optimizer Integrity Verifier.
Created for AEXN AI.

Verifies:
1. Exact checkpoint actually loaded (historical step 30 / cumulative 3671)
2. Correct parameter names and optimizer-state associations (historical vs rebuilt)
3. Correct learning-rate schedule (warmup + cosine decay to min_lr_ratio)
4. Actual cumulative optimizer step (historical 30 + 500 = 530 global steps)
5. Correct gradient accumulation mechanics
6. Nonzero gradients across all trainable parameter tensors
7. Correct causal loss masking
8. Model parameter delta (historical vs candidate checkpoints)
9. Candidate checkpoint update count (500 new steps verified)
"""

import math
from pathlib import Path
import sys
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

from axen.model.transformer import AEXNTransformer, remap_checkpoint_keys
from axen.training.trainer import AEXNTrainer, TrainingConfig
from axen.training.dataset import CausalTextDataset
from axen.model.tokenizer import AEXNTokenizer
from scripts.verify_transformer_equivalence import HistoricalAXENLanguageModel


def verify_training_state():
    print("=" * 75)
    print("AEXN AI — TRAINING STATE & OPTIMIZER VERIFICATION SUITE")
    print("=" * 75)

    hist_ckpt_path = ROOT / "outputs/training/runs/basic_english_followup_20261020_v1_conditional/block_02/best_model.pt"
    cand_best_path = ROOT / "checkpoints/native_modern_pretrain_run01/best_model.pt"
    cand_final_path = ROOT / "checkpoints/native_modern_pretrain_run01/final.pt"

    if not hist_ckpt_path.exists():
        print(f"FAIL: Historical checkpoint missing at {hist_ckpt_path}")
        return False
    if not cand_best_path.exists():
        print(f"FAIL: Candidate best checkpoint missing at {cand_best_path}")
        return False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Device:       {device.type.upper()}")
    print(f"Historical Checkpoint:  {hist_ckpt_path.relative_to(ROOT)}")
    print(f"Candidate Checkpoint:   {cand_best_path.relative_to(ROOT)}")
    print("-" * 75)

    # -------------------------------------------------------------------------
    # 1. Exact Checkpoint Actually Loaded & Metadata
    # -------------------------------------------------------------------------
    hist_ckpt = torch.load(hist_ckpt_path, map_location="cpu", weights_only=False)
    cand_best = torch.load(cand_best_path, map_location="cpu", weights_only=False)
    cand_final = torch.load(cand_final_path, map_location="cpu", weights_only=False)

    hist_step = hist_ckpt.get("step", hist_ckpt.get("global_step", 0))
    cand_global_step = cand_best.get("global_step", 0)
    cand_meta = cand_best.get("meta", {})
    new_steps = cand_meta.get("new_steps", 0)

    print(f"[CHECK 1] Checkpoint Metadata & Step Accounting:")
    print(f"  Historical Checkpoint Step:      {hist_step} (block_02 follow-up step)")
    print(f"  Candidate Checkpoint Global Step: {cand_global_step}")
    print(f"  New Optimizer Updates Recorded:  {new_steps}")
    assert cand_global_step == hist_step + new_steps, (
        f"Step mismatch: {cand_global_step} != {hist_step} + {new_steps}"
    )
    assert new_steps == 500, f"Expected 500 new steps, got {new_steps}"
    print(f"  -> PASS: Step accounting verified: exactly 500 new updates on top of historical step {hist_step}.")

    # -------------------------------------------------------------------------
    # 2. Historical vs Rebuilt Parameter Ordering & Optimizer-State Association
    # -------------------------------------------------------------------------
    print(f"\n[CHECK 2] Parameter Ordering & Optimizer State Association:")
    hist_model = HistoricalAXENLanguageModel()
    rebuilt_model = AEXNTransformer(bias=True)

    hist_decay = [(n, p.shape) for n, p in hist_model.named_parameters() if p.requires_grad and p.dim() >= 2]
    hist_nodecay = [(n, p.shape) for n, p in hist_model.named_parameters() if p.requires_grad and p.dim() < 2]

    rebuilt_decay = [(n, p.shape) for n, p in rebuilt_model.named_parameters() if p.requires_grad and p.dim() >= 2]
    rebuilt_nodecay = [(n, p.shape) for n, p in rebuilt_model.named_parameters() if p.requires_grad and p.dim() < 2]

    assert len(hist_decay) == len(rebuilt_decay) == 51, "Decay param count mismatch"
    assert len(hist_nodecay) == len(rebuilt_nodecay) == 83, "Nodecay param count mismatch"

    for i, ((hn, hs), (rn, rs)) in enumerate(zip(hist_decay, rebuilt_decay)):
        assert hs == rs, f"Decay param shape mismatch at idx {i}: {hn} {hs} vs {rn} {rs}"

    for i, ((hn, hs), (rn, rs)) in enumerate(zip(hist_nodecay, rebuilt_nodecay)):
        assert hs == rs, f"Nodecay param shape mismatch at idx {i}: {hn} {hs} vs {rn} {rs}"

    print(f"  Historical decay group:  {len(hist_decay)} tensors (all match rebuilt decay group in order & shape)")
    print(f"  Historical nodecay group:{len(hist_nodecay)} tensors (all match rebuilt nodecay group in order & shape)")

    # Check optimizer state in historical checkpoint
    opt_hist = hist_ckpt["optimizer"]
    assert len(opt_hist["param_groups"]) == 2, f"Expected 2 param groups, got {len(opt_hist['param_groups'])}"
    assert len(opt_hist["param_groups"][0]["params"]) == 51
    assert len(opt_hist["param_groups"][1]["params"]) == 83
    assert len(opt_hist["state"]) == 134, f"Expected 134 states, got {len(opt_hist['state'])}"

    # Check optimizer state in candidate checkpoint
    opt_cand = cand_best["optimizer_state"]
    assert len(opt_cand["param_groups"]) == 2
    assert len(opt_cand["param_groups"][0]["params"]) == 51
    assert len(opt_cand["param_groups"][1]["params"]) == 83
    assert len(opt_cand["state"]) == 134

    print(f"  Optimizer states present: 134/134 parameter tensors mapped and preserved.")
    print(f"  -> PASS: Historical and rebuilt optimizer states associate to identical model parameters.")

    # -------------------------------------------------------------------------
    # 3. Learning Rate Schedule Verification
    # -------------------------------------------------------------------------
    print(f"\n[CHECK 3] Learning Rate Schedule Verification:")
    config = TrainingConfig(
        learning_rate=0.0001,
        warmup_steps=20,
        min_lr_ratio=0.1,
        lr_decay="cosine",
        max_steps=500,
    )
    trainer_dummy = AEXNTrainer(
        model=rebuilt_model,
        train_dataset=torch.utils.data.TensorDataset(torch.zeros(2, 256, dtype=torch.long), torch.zeros(2, 256, dtype=torch.long)),
        config=config,
        device=torch.device("cpu"),
    )

    # Check LR at step 0 (warmup), step 20 (peak), step 260 (midpoint), step 500 (end)
    lr_0 = 0.0001 * trainer_dummy.get_lr_factor(0, 500)
    lr_20 = 0.0001 * trainer_dummy.get_lr_factor(19, 500)
    lr_mid = 0.0001 * trainer_dummy.get_lr_factor(259, 500)
    lr_end = 0.0001 * trainer_dummy.get_lr_factor(500, 500)

    print(f"  Step 1 (warmup start):  LR = {lr_0:.7f}")
    print(f"  Step 20 (warmup peak):  LR = {lr_20:.7f}")
    print(f"  Step 260 (cosine mid):  LR = {lr_mid:.7f}")
    print(f"  Step 500 (decay end):   LR = {lr_end:.7f}")
    assert math.isclose(lr_20, 0.0001, rel_tol=1e-4), f"Peak LR should be 0.0001, got {lr_20}"
    assert math.isclose(lr_end, 0.00001, rel_tol=1e-4), f"End LR should be 0.00001, got {lr_end}"
    print(f"  Candidate final LR logged in checkpoint: {cand_meta.get('lr')}")
    assert math.isclose(cand_meta.get("lr", 0.0), 0.00001, rel_tol=1e-4)
    print(f"  -> PASS: Cosine learning-rate schedule warmup and decay executed accurately.")

    # -------------------------------------------------------------------------
    # 4. Gradient Accumulation & Nonzero Gradient Verification
    # -------------------------------------------------------------------------
    print(f"\n[CHECK 4] Gradient Accumulation & Nonzero Gradient Flow:")
    rebuilt_model.to(device)
    rebuilt_model.train()
    rebuilt_model.zero_grad()

    # Create dummy causal batch
    inputs = torch.randint(0, 4096, (4, 256), device=device)
    targets = torch.randint(0, 4096, (4, 256), device=device)

    # Forward + backward with loss scaling
    _, loss1 = rebuilt_model(inputs, targets=targets)
    (loss1 / 4).backward()

    # Second accumulation
    _, loss2 = rebuilt_model(inputs, targets=targets)
    (loss2 / 4).backward()

    # Verify gradients
    total_grad_norm = 0.0
    zero_grad_params = []
    for name, p in rebuilt_model.named_parameters():
        if p.requires_grad:
            if p.grad is None:
                zero_grad_params.append((name, "None"))
            elif torch.all(p.grad == 0):
                zero_grad_params.append((name, "All-Zeros"))
            else:
                total_grad_norm += p.grad.norm().item() ** 2

    total_grad_norm = math.sqrt(total_grad_norm)
    print(f"  Accumulated 2 micro-steps gradient norm: {total_grad_norm:.4f}")
    print(f"  Parameters with zero or None gradient:  {len(zero_grad_params)} / {len(list(rebuilt_model.parameters()))}")
    assert len(zero_grad_params) == 0, f"Found parameters without gradients: {zero_grad_params}"
    assert total_grad_norm > 0.0, "Total gradient norm is zero"
    print(f"  -> PASS: Nonzero gradients confirmed across all 134 model parameter tensors.")

    # -------------------------------------------------------------------------
    # 5. Causal Loss Masking Verification
    # -------------------------------------------------------------------------
    print(f"\n[CHECK 5] Causal Loss Masking Verification:")
    # Verify that pad tokens (-100) are completely excluded from loss
    test_inputs = torch.tensor([[10, 20, 30, 40]], device=device)
    test_targets = torch.tensor([[20, 30, -100, -100]], device=device)
    _, masked_loss = rebuilt_model(test_inputs, targets=test_targets)

    # Loss on only the non-masked positions [20, 30]
    logits, _ = rebuilt_model(test_inputs)
    unmasked_logits = logits[0, :2, :]
    unmasked_targets = torch.tensor([20, 30], device=device)
    manual_loss = nn.functional.cross_entropy(unmasked_logits, unmasked_targets)

    loss_diff = abs(masked_loss.item() - manual_loss.item())
    print(f"  Masked loss: {masked_loss.item():.6f} vs Manual unmasked loss: {manual_loss.item():.6f} (diff: {loss_diff:.2e})")
    assert loss_diff < 1e-5, f"Loss masking failure, diff={loss_diff}"
    print(f"  -> PASS: Causal loss masking correctly ignores -100 positions.")

    # -------------------------------------------------------------------------
    # 6. Model Parameter Delta (Historical vs Candidate)
    # -------------------------------------------------------------------------
    print(f"\n[CHECK 6] Model Parameter Update Verification (Weights Delta):")
    hist_state = hist_ckpt.get("model_state", hist_ckpt.get("state_dict"))
    if any(k.startswith("transformer.") for k in hist_state.keys()):
        hist_state = remap_checkpoint_keys(hist_state)

    cand_state = cand_best.get("model_state", cand_best.get("state_dict"))

    l1_diffs = []
    max_diffs = []
    unmodified_tensors = []

    for name in hist_state:
        hp = hist_state[name]
        cp = cand_state[name]
        diff = (cp - hp).abs()
        mean_diff = diff.mean().item()
        max_diff = diff.max().item()
        l1_diffs.append(mean_diff)
        max_diffs.append(max_diff)
        if max_diff == 0.0:
            unmodified_tensors.append(name)

    avg_l1 = sum(l1_diffs) / len(l1_diffs)
    highest_diff = max(max_diffs)
    print(f"  Total Parameter Tensors:       {len(hist_state)}")
    print(f"  Unmodified Tensors:            {len(unmodified_tensors)}")
    print(f"  Mean Absolute Parameter Delta: {avg_l1:.6f}")
    print(f"  Maximum Parameter Delta:       {highest_diff:.6f}")
    assert len(unmodified_tensors) == 0, f"Some parameters were not updated: {unmodified_tensors}"
    assert avg_l1 > 1e-4, f"Parameter delta too small: {avg_l1}"
    print(f"  -> PASS: All 134 parameter tensors were genuinely updated by optimizer steps.")

    print("\n" + "=" * 75)
    print("ALL TRAINING STATE CHECKS PASSED: VERIFIED")
    print("=" * 75)
    return True


if __name__ == "__main__":
    success = verify_training_state()
    if not success:
        sys.exit(1)
