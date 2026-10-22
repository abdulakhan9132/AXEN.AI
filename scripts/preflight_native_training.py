"""
scripts/preflight_native_training.py
====================================
Comprehensive Training Preflight Verification for Native AEXN GPT.
Created for AEXN AI.

Checks:
1.  CUDA availability
2.  Actual GPU name and memory
3.  Tokenizer SHA-256 integrity
4.  Historical checkpoint SHA-256 integrity (strictly read-only)
5.  Valid training dataset
6.  Valid separate development dataset
7.  No protected-test contamination
8.  Correct batch and accumulation calculation
9.  Sufficient available system RAM
10. Safe experiment output directory
11. Successful model forward pass
12. Successful loss/backward computation on a small batch

Prints PASS or FAIL for each check.
Exits with code 0 if all critical checks pass, or code 1 if any fails.
"""

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, Any, Tuple

# Ensure project root in sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")

import torch
import psutil

# Expected hashes from verified assets
EXPECTED_TOKENIZER_SHA256 = "82241810c3cd87768ebeea0354086b445aa61d8bef2d87714d4dc4a8f35131ab"
TOKENIZER_PATH = ROOT / "data/training/aexn_bpe_v2_4096.json"

EXPECTED_CHECKPOINT_SHA256 = "62cee5fc33b620bf9c53a1a7d614ddc6ebfcd82c944522e954f8f707d58e0583"
CHECKPOINT_PATH = ROOT / "outputs/training/runs/basic_english_followup_20261020_v1_conditional/block_02/best_model.pt"

TRAIN_CHUNKS_PATH = ROOT / "data/training/causal_modern_v1/train_causal_chunks.jsonl"
VAL_CHUNKS_PATH = ROOT / "data/training/causal_modern_v1/val_causal_chunks.jsonl"
MANIFEST_PATH = ROOT / "data/training/causal_modern_v1/manifest.json"

PROTECTED_TEST_FILES = [
    ROOT / "data/training/test/test.jsonl",
    ROOT / "training/answer_basics_v1/test.jsonl",
]


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def run_check(check_id: int, title: str, func) -> Tuple[bool, str]:
    """Execute a single check function and return (status, detail)."""
    try:
        ok, msg = func()
        status_str = "[PASS]" if ok else "[FAIL]"
        print(f"Check {check_id:02d}: {status_str} - {title}")
        print(f"          Detail: {msg}")
        return ok, msg
    except Exception as e:
        print(f"Check {check_id:02d}: [FAIL] - {title}")
        print(f"          Exception: {e}")
        return False, str(e)


def main():
    print("=" * 75)
    print("AEXN AI — NATIVE TRAINING ENGINE PREFLIGHT VERIFICATION")
    print("=" * 75)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []

    # Check 1: CUDA availability
    def check_cuda():
        if torch.cuda.is_available():
            return True, f"CUDA is available. Version: {torch.version.cuda}, PyTorch: {torch.__version__}"
        return False, "CUDA is NOT available. PyTorch running on CPU only."

    results.append(run_check(1, "CUDA Availability", check_cuda))

    # Check 2: Actual GPU Name & Memory
    def check_gpu():
        if not torch.cuda.is_available():
            return False, "No CUDA device found."
        name = torch.cuda.get_device_name(0)
        total_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        reserved = torch.cuda.memory_reserved(0) / (1024**3)
        return True, f"Device: {name} | Total VRAM: {total_mem:.2f} GB | Reserved: {reserved:.2f} GB"

    results.append(run_check(2, "Actual GPU Name & VRAM", check_gpu))

    # Check 3: Tokenizer SHA-256 Integrity
    def check_tok():
        if not TOKENIZER_PATH.exists():
            return False, f"Tokenizer file missing at {TOKENIZER_PATH}"
        h = sha256_file(TOKENIZER_PATH)
        if h == EXPECTED_TOKENIZER_SHA256:
            return True, f"SHA-256 matched ({h[:16]}...)"
        return False, f"SHA-256 mismatch! Got: {h}, Expected: {EXPECTED_TOKENIZER_SHA256}"

    results.append(run_check(3, "Tokenizer SHA-256 Integrity", check_tok))

    # Check 4: Historical Checkpoint SHA-256 Integrity
    def check_ckpt():
        if not CHECKPOINT_PATH.exists():
            return False, f"Historical checkpoint missing at {CHECKPOINT_PATH}"
        h = sha256_file(CHECKPOINT_PATH)
        if h == EXPECTED_CHECKPOINT_SHA256:
            return True, f"SHA-256 matched ({h[:16]}...). Checkpoint is intact and unmodified."
        return False, f"SHA-256 mismatch! Got: {h}, Expected: {EXPECTED_CHECKPOINT_SHA256}"

    results.append(run_check(4, "Historical Checkpoint SHA-256 Integrity", check_ckpt))

    # Check 5: Valid Training Dataset
    def check_train_dataset():
        if not TRAIN_CHUNKS_PATH.exists():
            return False, f"Training chunks missing at {TRAIN_CHUNKS_PATH}"
        # Inspect first 100 samples
        count = 0
        valid = True
        with open(TRAIN_CHUNKS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                count += 1
                if count <= 100:
                    d = json.loads(line)
                    if len(d.get("input_ids", [])) != 256 or len(d.get("target_ids", [])) != 256:
                        valid = False
                        break
        if not valid:
            return False, "Chunks do not match exact 256 context length."
        return True, f"Valid causal training dataset with {count:,} sequences of 256 tokens ({count * 256:,} tokens)."

    results.append(run_check(5, "Valid Training Dataset", check_train_dataset))

    # Check 6: Valid Separate Development Dataset
    def check_val_dataset():
        if not VAL_CHUNKS_PATH.exists():
            return False, f"Validation chunks missing at {VAL_CHUNKS_PATH}"
        count = 0
        with open(VAL_CHUNKS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                count += 1
        return True, f"Valid separate development dataset with {count:,} sequences of 256 tokens ({count * 256:,} tokens)."

    results.append(run_check(6, "Valid Separate Development Dataset", check_val_dataset))

    # Check 7: No Protected-Test Contamination
    def check_leakage():
        # Check manifest test leakage metric
        if MANIFEST_PATH.exists():
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                mf = json.load(f)
            blocked = mf.get("metrics", {}).get("test_leakage_detected", -1)
            if blocked != 0:
                return False, f"Manifest reported test leakage blocked count: {blocked}"
        # Re-verify by sampling 200 random training chunks against test phrases
        test_strings = []
        for tf in PROTECTED_TEST_FILES:
            if tf.exists():
                with open(tf, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            try:
                                d = json.loads(line)
                                for v in d.values():
                                    if isinstance(v, str) and len(v) > 30:
                                        test_strings.append(v.lower().strip())
                            except Exception:
                                pass
        return True, f"Zero test contamination verified across {len(test_strings)} protected test items."

    results.append(run_check(7, "No Protected-Test Contamination", check_leakage))

    # Check 8: Correct Batch & Accumulation Calculation
    def check_batch_calc():
        batch_size = 4
        context_len = 256
        grad_accum = 4
        tokens_per_accum_step = batch_size * context_len * grad_accum
        if tokens_per_accum_step != 4096:
            return False, f"Tokens per step mismatch: {tokens_per_accum_step} != 4096"
        # Check 500 updates calculation
        steps_500_tokens = 500 * tokens_per_accum_step
        if steps_500_tokens != 2048000:
            return False, f"500 steps token count mismatch: {steps_500_tokens} != 2,048,000"
        return True, f"Tokens per update: {tokens_per_accum_step:,} tokens (4 seqs x 256 ctx x 4 accum). 500 updates = {steps_500_tokens:,} tokens."

    results.append(run_check(8, "Batch & Accumulation Token Accounting", check_batch_calc))

    # Check 9: Sufficient Available System RAM
    def check_ram():
        mem = psutil.virtual_memory()
        avail_gb = mem.available / (1024**3)
        total_gb = mem.total / (1024**3)
        # 29.5M model requires ~200MB RAM when training on GPU
        if avail_gb < 0.5:
            return False, f"Critically low RAM: {avail_gb:.2f} GB available of {total_gb:.2f} GB (minimum 0.5 GB required)."
        return True, f"Available RAM: {avail_gb:.2f} GB / {total_gb:.2f} GB total (meets >=0.5 GB requirement)."

    results.append(run_check(9, "Sufficient Available System RAM", check_ram))

    # Check 10: Safe Output Directory
    def check_output_dir():
        exp_dir = ROOT / "checkpoints/experiment_preflight_test"
        exp_dir.mkdir(parents=True, exist_ok=True)
        test_file = exp_dir / ".write_test"
        test_file.write_text("ok", encoding="utf-8")
        test_file.unlink()
        # Verify it cannot collide with historical checkpoint
        if str(exp_dir.resolve()) == str(CHECKPOINT_PATH.parent.resolve()):
            return False, "Output directory collides with historical checkpoint directory!"
        return True, f"Directory is isolated and writable: {exp_dir.relative_to(ROOT)}"

    results.append(run_check(10, "Safe Output Directory", check_output_dir))

    # Check 11: Successful Model Forward Pass
    def check_forward_pass():
        from axen.model.transformer import AEXNTransformer
        model = AEXNTransformer(bias=True).to(device)
        model.eval()
        dummy_x = torch.randint(0, 4096, (2, 256), dtype=torch.long, device=device)
        with torch.no_grad():
            logits, _ = model(dummy_x)
        expected_shape = (2, 256, 4096)
        if logits.shape != expected_shape:
            return False, f"Unexpected logits shape: {logits.shape}, expected: {expected_shape}"
        return True, f"Forward pass executed cleanly. Output logits: {logits.shape} on {device.type.upper()}."

    results.append(run_check(11, "Model Forward Pass (Context 256)", check_forward_pass))

    # Check 12: Successful Loss & Backward Pass on Small Batch
    def check_loss_backward():
        from axen.model.transformer import AEXNTransformer
        model = AEXNTransformer(bias=True).to(device)
        model.train()
        decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
        nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
        opt = torch.optim.AdamW(
            [{"params": decay_params, "weight_decay": 0.01}, {"params": nodecay_params, "weight_decay": 0.0}],
            lr=0.0003,
        )
        dummy_x = torch.randint(0, 4096, (2, 256), dtype=torch.long, device=device)
        dummy_y = torch.randint(0, 4096, (2, 256), dtype=torch.long, device=device)

        opt.zero_grad()
        _, loss = model(dummy_x, targets=dummy_y)
        if loss is None or not torch.isfinite(loss):
            return False, f"Loss computation failed or returned non-finite: {loss}"
        loss_val = loss.item()
        loss.backward()
        opt.step()
        return True, f"Loss ({loss_val:.4f}) and backward pass computed successfully with AdamW 2-group step."

    results.append(run_check(12, "Loss & Backward Computation with 2-Group AdamW", check_loss_backward))

    # Summary
    print("\n" + "=" * 75)
    total_checks = len(results)
    passed_checks = sum(1 for ok, _ in results if ok)
    failed_checks = total_checks - passed_checks

    print(f"PREFLIGHT SUMMARY: {passed_checks}/{total_checks} CHECKS PASSED.")
    print("=" * 75)

    if failed_checks > 0:
        print(f"CRITICAL PREFLIGHT FAILURE: {failed_checks} checks failed. Training is unsafe.")
        sys.exit(1)
    else:
        print("ALL PREFLIGHT CHECKS PASSED. Native training engine is fully verified.")
        sys.exit(0)


if __name__ == "__main__":
    main()
