"""
scripts/run_step4_comparison.py
===============================
Comparative English generation evaluation for Stage A 20M pretraining.
Compares:
1. Original Historical Baseline
2. Previous Stage A Candidate (1000-step run)
3. New Best Checkpoint (20M native_english_20m_run01)

Prompts tested under both Greedy (temp=0.0) and Fixed-Seed Sampling (temp=0.7, top_p=0.9, seed=42):
1. The sun rises in the
2. Water is a chemical
3. A computer is an electronic
4. Python is a programming
5. The human brain is responsible for
6. Gravity causes objects to
7. An algorithm is a series of
"""

import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

from axen.model.transformer import AEXNTransformer
from axen.model.tokenizer import AEXNTokenizer
from scripts.evaluate_native import generate_trace, compute_sha256

TEST_PROMPTS = [
    "The sun rises in the",
    "Water is a chemical",
    "A computer is an electronic",
    "Python is a programming",
    "The human brain is responsible for",
    "Gravity causes objects to",
    "An algorithm is a series of",
]

CHECKPOINTS = [
    ("Original Baseline", Path("outputs/training/runs/basic_english_followup_20261020_v1_conditional/block_02/best_model.pt")),
    ("Previous Stage A Candidate", Path("checkpoints/curriculum_stage_a_pretrain/best_model.pt")),
    ("New 20M Best Checkpoint", Path("checkpoints/native_english_20m_run01/best_model.pt")),
]

def run_evaluation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AEXNTokenizer()
    print("=" * 80)
    print("AEXN GPT — STEP 4 COMPARATIVE ENGLISH GENERATION EVALUATION")
    print(f"Device: {device.type.upper()}")
    print("=" * 80)

    all_results = {}

    for label, ckpt_path in CHECKPOINTS:
        print(f"\n{'#' * 80}")
        print(f"EVALUATING: {label.upper()}")
        print(f"Path: {ckpt_path}")
        if not ckpt_path.exists():
            print(f"ERROR: Checkpoint not found: {ckpt_path}")
            continue

        sha = compute_sha256(ckpt_path)
        print(f"SHA-256: {sha}")

        model = AEXNTransformer(bias=True).to(device)
        model.load_weights(ckpt_path, map_location=str(device))
        model.eval()

        ckpt_results = {"greedy": [], "sampled": []}

        # 1. Greedy Pass
        print(f"\n--- [1] DETERMINISTIC GREEDY (temp=0.0) ---")
        for idx, prompt in enumerate(TEST_PROMPTS, 1):
            out, stop_reason, gen_ids, metrics, pillars, _ = generate_trace(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=48,
                temperature=0.0,
                top_p=1.0,
                repetition_penalty=1.0,
                seed=42,
                device=device,
            )
            full_text = prompt + " " + out if out else prompt
            ckpt_results["greedy"].append({
                "prompt": prompt,
                "continuation": out,
                "full_text": full_text,
                "pillars": pillars,
                "metrics": metrics,
                "stop_reason": stop_reason,
            })
            print(f"Prompt {idx}: {repr(prompt)}")
            print(f"  Complete Output : {repr(full_text)}")
            print(f"  Pillars         : Coherence={pillars['coherence']:.1f}/10 | Repetition={pillars['repetition_pct']:.1f}% | Grammar={pillars['grammar']:.1f}/10 | Relevance={pillars['topic_relevance']:.1f}/10")

        # 2. Fixed-Seed Sampling Pass
        print(f"\n--- [2] FIXED-SEED SAMPLING (temp=0.7, top_p=0.9, seed=42) ---")
        for idx, prompt in enumerate(TEST_PROMPTS, 1):
            out, stop_reason, gen_ids, metrics, pillars, _ = generate_trace(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=48,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.0,
                seed=42,
                device=device,
            )
            full_text = prompt + " " + out if out else prompt
            ckpt_results["sampled"].append({
                "prompt": prompt,
                "continuation": out,
                "full_text": full_text,
                "pillars": pillars,
                "metrics": metrics,
                "stop_reason": stop_reason,
            })
            print(f"Prompt {idx}: {repr(prompt)}")
            print(f"  Complete Output : {repr(full_text)}")
            print(f"  Pillars         : Coherence={pillars['coherence']:.1f}/10 | Repetition={pillars['repetition_pct']:.1f}% | Grammar={pillars['grammar']:.1f}/10 | Relevance={pillars['topic_relevance']:.1f}/10")

        all_results[label] = ckpt_results

    # Print Comparative Summary
    print(f"\n{'=' * 80}")
    print("FIVE-PILLAR SUMMARY COMPARISON TABLE")
    print(f"{'=' * 80}")
    print(f"{'Checkpoint':<30} | {'Mode':<8} | {'Coherence':<10} | {'Repetition':<11} | {'Grammar':<8} | {'Relevance':<10}")
    print("-" * 88)
    for label, res in all_results.items():
        for pass_key, pass_name in [("greedy", "Greedy"), ("sampled", "Sampled")]:
            pass_items = res[pass_key]
            avg_coh = sum(p["pillars"]["coherence"] for p in pass_items) / len(pass_items)
            avg_rep = sum(p["pillars"]["repetition_pct"] for p in pass_items) / len(pass_items)
            avg_gra = sum(p["pillars"]["grammar"] for p in pass_items) / len(pass_items)
            avg_rel = sum(p["pillars"]["topic_relevance"] for p in pass_items) / len(pass_items)
            print(f"{label:<30} | {pass_name:<8} | {avg_coh:>9.2f}/10 | {avg_rep:>10.1f}% | {avg_gra:>7.2f}/10 | {avg_rel:>9.2f}/10")

if __name__ == "__main__":
    run_evaluation()
