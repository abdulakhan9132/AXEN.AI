"""
scripts/verify_checkpoints.py
=============================
Inspect checkpoints, hashes, global steps, metadata, recompute validation loss,
and run generations on best_model.pt and final.pt.
"""

import datetime
import hashlib
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

from axen.model.transformer import AEXNTransformer
from axen.model.tokenizer import AEXNTokenizer
from axen.training.dataset import CausalTextDataset
from axen.training.trainer import AEXNTrainer, TrainingConfig
from scripts.evaluate_native import generate_trace, compute_sha256

CHECKPOINT_DIR = Path("checkpoints/native_english_20m_run01")
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pt"
FINAL_MODEL_PATH = CHECKPOINT_DIR / "final.pt"
VAL_DATA_PATH = Path("data/training/causal_modern_v3/val_causal_chunks.jsonl")

TEST_PROMPTS = [
    "The sun rises in the",
    "Water is a chemical",
    "A computer is an electronic",
    "Python is a programming",
    "The human brain is responsible for",
    "Gravity causes objects to",
    "An algorithm is a series of",
]


def inspect_metadata():
    print("=" * 80)
    print("1. CHECKPOINT INSPECTION & METADATA VERIFICATION")
    print("=" * 80)
    
    for name, p in [("best_model.pt", BEST_MODEL_PATH), ("final.pt", FINAL_MODEL_PATH)]:
        if not p.exists():
            print(f"[MISSING] {name} does not exist at {p}")
            continue
        
        sha = compute_sha256(p)
        size_mb = p.stat().st_size / (1024**2)
        mtime = datetime.datetime.fromtimestamp(p.stat().st_mtime).isoformat()
        
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        print(f"\n--- Checkpoint: {name} ---")
        print(f"Path:                {p}")
        print(f"SHA-256:             {sha}")
        print(f"File Size:           {size_mb:.2f} MB")
        print(f"Last Modified:       {mtime}")
        print(f"Global Step:         {ckpt.get('global_step')}")
        print(f"Epoch:               {ckpt.get('epoch')}")
        print(f"Best Eval Loss Saved:{ckpt.get('best_eval_loss')}")
        print(f"Meta dict:           {ckpt.get('meta')}")


def recompute_validation_losses():
    print("\n" + "=" * 80)
    print("2. INDEPENDENT VALIDATION LOSS RECOMPUTATION")
    print(f"Validation Dataset: {VAL_DATA_PATH}")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device.type.upper()}")
    
    val_dataset = CausalTextDataset(VAL_DATA_PATH)
    print(f"Validation sequences: {len(val_dataset)} (x 256 tokens = {len(val_dataset)*256:,} tokens)")
    
    for name, p in [("best_model.pt", BEST_MODEL_PATH), ("final.pt", FINAL_MODEL_PATH)]:
        model = AEXNTransformer(bias=True).to(device)
        model.load_weights(p, map_location=str(device))
        
        cfg = TrainingConfig(batch_size=4, grad_accum_steps=4, mixed_precision=True)
        trainer = AEXNTrainer(model=model, train_dataset=val_dataset, eval_dataset=val_dataset, config=cfg, device=device)
        
        # Independently evaluate across the full validation dataset
        recomputed_loss = trainer.evaluate()
        print(f"[{name}] Independently Recomputed Dev Loss: {recomputed_loss:.6f}")


def run_comparative_generations():
    print("\n" + "=" * 80)
    print("3. ACTUAL NATIVE GENERATION (BEST_MODEL.PT vs FINAL.PT)")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AEXNTokenizer()
    
    models = {}
    for name, p in [("best_model.pt", BEST_MODEL_PATH), ("final.pt", FINAL_MODEL_PATH)]:
        m = AEXNTransformer(bias=True).to(device)
        m.load_weights(p, map_location=str(device))
        m.eval()
        models[name] = m
    
    for mode_name, temp, top_p in [("Deterministic Greedy (temp=0.0)", 0.0, 1.0), ("Fixed-Seed Sampling (temp=0.7, top_p=0.9, seed=42)", 0.7, 0.9)]:
        print(f"\n{'-' * 80}")
        print(f"DECODING: {mode_name}")
        print(f"{'-' * 80}")
        
        for idx, prompt in enumerate(TEST_PROMPTS, 1):
            print(f"\nPrompt {idx}: {repr(prompt)}")
            for ckpt_name in ["best_model.pt", "final.pt"]:
                m = models[ckpt_name]
                out, stop_reason, gen_ids, metrics, pillars, _ = generate_trace(
                    model=m,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    max_new_tokens=48,
                    temperature=temp,
                    top_p=top_p,
                    repetition_penalty=1.0,
                    seed=42,
                    device=device,
                )
                full_text = prompt + " " + out if out else prompt
                print(f"  [{ckpt_name}]")
                print(f"    Full Output: {repr(full_text)}")
                print(f"    Stop Reason: {stop_reason}")
                print(f"    Metrics:     Repetition={pillars['repetition_pct']:.1f}% | Grammar={pillars['grammar']:.1f}/10 | Coherence={pillars['coherence']:.1f}/10")


def check_stage_b_status():
    print("\n" + "=" * 80)
    print("4. STAGE B DATASET AUDIT")
    print("=" * 80)
    
    for sft_path in [
        Path("data/training/train.jsonl"),
        Path("data/training/curriculum/stage_b_sft.jsonl"),
        Path("data/training/sft/train.jsonl"),
    ]:
        if sft_path.exists():
            with open(sft_path, "r", encoding="utf-8") as f:
                lines = [l.strip() for l in f if l.strip()]
            print(f"File: {sft_path}")
            print(f"  Total records: {len(lines)}")
            # Sample first record
            try:
                first = json.loads(lines[0])
                print(f"  First record keys: {list(first.keys())}")
            except Exception:
                pass


if __name__ == "__main__":
    inspect_metadata()
    recompute_validation_losses()
    run_comparative_generations()
    check_stage_b_status()
