"""
scripts/run_100_eval.py
=======================
Rigorous, Ground-Truth 100-Item Factual Evaluation Suite for AEXN Native Transformer.

Evaluates against data/eval/held_out_100_factual_benchmark.json:
- Repetition rate (%)
- Clean EOS termination (%)
- Malformed text / punctuation spam (%)
- Dialogue delimiter leakage (%)
- Objective factual target match (%)
- Negative attractor drift (%)
- Syntactic formation vs Genuine semantic coherence (distinguished explicitly)
"""

import json
from pathlib import Path
import re
import sys
from typing import Dict, Any, List
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

from axen.model.transformer import AEXNTransformer
from axen.model.tokenizer import AEXNTokenizer
from scripts.evaluate_native import generate_trace

BENCHMARK_PATH = ROOT / "data/eval/held_out_100_factual_benchmark.json"

CHECKPOINTS = [
    ("Historical Baseline", ROOT / "outputs/training/runs/basic_english_followup_20261020_v1_conditional/block_02/best_model.pt"),
    ("Final 20M Trained", ROOT / "checkpoints/native_english_20m_run01/final.pt"),
]


def load_benchmark() -> List[Dict[str, Any]]:
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(f"Benchmark file missing: {BENCHMARK_PATH}")
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_item(item: Dict[str, Any], continuation: str, stop_reason: str) -> Dict[str, Any]:
    text = continuation.strip()
    words = text.split()
    lower_text = text.lower()
    
    # 1. Clean EOS termination
    clean_eos = "EOS Token" in stop_reason
    
    # 2. Dialogue Delimiter Leakage
    dialogue_leak = any(delim in text for delim in ["User:", "USER:", "Agent:", "ASSISTANT:", "\nUser", "\nAgent"])
    
    # 3. Malformed Text / Punctuation Spam
    punct_count = sum(1 for ch in text if ch in '",;:-_@#')
    punct_ratio = punct_count / max(1, len(text))
    malformed = punct_ratio > 0.35 or any(w.count('"') > 2 for w in words) or "@-@" in text
    
    # 4. Repetition Check (duplicate bigrams/trigrams)
    clean_tokens = [w.lower().strip(".,;:\"'!?") for w in words if w.strip(".,;:\"'!?")]
    repeated = False
    if len(clean_tokens) >= 4:
        for i in range(len(clean_tokens) - 3):
            if clean_tokens[i:i+2] == clean_tokens[i+2:i+4]:
                repeated = True
                break
    
    # 5. Objective Factual Target Match
    # True if any canonical expected target keyword appears in continuation
    expected = [t.lower() for t in item.get("expected_targets", [])]
    factual_match = any(re.search(r'\b' + re.escape(tgt) + r'\b', lower_text) for tgt in expected)
    
    # 6. Negative Attractor Drift
    attractors = [a.lower() for a in item.get("negative_attractors", [])]
    attractor_hit = any(re.search(r'\b' + re.escape(att) + r'\b', lower_text) for att in attractors)
    
    # 7. Syntactic Formation (valid words, spacing, clauses)
    syntactically_formed = (len(words) >= 2 and not malformed and not dialogue_leak)
    
    # 8. Genuine Coherence & Semantic Meaningfulness:
    # Must be syntactically formed, not repeated, on-topic (no negative attractor drift),
    # AND produce the factual target or a relevant on-domain completion.
    genuine_semantic_success = (syntactically_formed and not repeated and not attractor_hit and factual_match)

    return {
        "clean_eos": clean_eos,
        "dialogue_leak": dialogue_leak,
        "malformed": malformed,
        "repeated": repeated,
        "factual_match": factual_match,
        "attractor_hit": attractor_hit,
        "syntactically_formed": syntactically_formed,
        "genuine_semantic_success": genuine_semantic_success,
    }


def run_benchmark():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AEXNTokenizer()
    benchmark_items = load_benchmark()
    print("=" * 85)
    print(f"AEXN GPT — RIGOROUS 100-ITEM FACTUAL BENCHMARK EVALUATION (Device: {device})")
    print(f"Benchmark Path: {BENCHMARK_PATH} ({len(benchmark_items)} items)")
    print("=" * 85)

    all_results = {}

    for label, ckpt_p in CHECKPOINTS:
        if not ckpt_p.exists():
            print(f"Skipping {label}: Checkpoint not found at {ckpt_p}")
            continue

        print(f"\nLoading {label} from {ckpt_p}...")
        model = AEXNTransformer(bias=True).to(device)
        model.load_weights(ckpt_p, map_location=str(device))
        model.eval()

        ckpt_results = {}
        for mode_name, temp, top_p in [("greedy", 0.0, 1.0), ("sampled", 0.7, 0.9)]:
            mode_items = []
            for item in benchmark_items:
                prompt = item["prompt"]
                out, stop_reason, gen_ids, metrics, pillars, _ = generate_trace(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    max_new_tokens=32,
                    temperature=temp,
                    top_p=top_p,
                    repetition_penalty=1.0,
                    seed=42,
                    device=device,
                )
                eval_metrics = evaluate_item(item, out, stop_reason)
                mode_items.append({
                    "id": item["id"],
                    "domain": item["domain"],
                    "prompt": prompt,
                    "expected_targets": item["expected_targets"],
                    "continuation": out,
                    "stop_reason": stop_reason,
                    "metrics": eval_metrics,
                })
            ckpt_results[mode_name] = mode_items

        all_results[label] = ckpt_results

    # Print Comparative Table
    print("\n" + "=" * 85)
    print("OBJECTIVE MEASUREMENTS SUMMARY (100 HELD-OUT FACTUAL BENCHMARK ITEMS)")
    print("=" * 85)
    header = (
        f"{'Checkpoint':<20} | {'Mode':<7} | {'Factual Match':<13} | "
        f"{'Clean EOS':<9} | {'Attractor Drift':<15} | {'Repeat':<7} | {'Leak':<6} | {'Surface Form':<12}"
    )
    print(header)
    print("-" * 105)

    for label in all_results:
        for mode in ["greedy", "sampled"]:
            res = all_results[label][mode]
            n = len(res)
            fac_pct = sum(1 for r in res if r["metrics"]["factual_match"]) / n * 100
            eos_pct = sum(1 for r in res if r["metrics"]["clean_eos"]) / n * 100
            att_pct = sum(1 for r in res if r["metrics"]["attractor_hit"]) / n * 100
            rep_pct = sum(1 for r in res if r["metrics"]["repeated"]) / n * 100
            leak_pct = sum(1 for r in res if r["metrics"]["dialogue_leak"]) / n * 100
            syn_pct = sum(1 for r in res if r["metrics"]["syntactically_formed"]) / n * 100

            print(
                f"{label:<20} | {mode:<7} | {fac_pct:>11.1f}% | "
                f"{eos_pct:>8.1f}% | {att_pct:>14.1f}% | {rep_pct:>6.1f}% | {leak_pct:>5.1f}% | {syn_pct:>11.1f}%"
            )

    # Save to disk
    out_json = ROOT / "checkpoints/native_english_20m_run01/100_prompt_eval_results_v2.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved verified benchmark results to {out_json}")

    # Print sample successes and failures
    final_res = all_results.get("Final 20M Trained", {})
    if final_res:
        print("\n" + "=" * 85)
        print("SAMPLE GENERATIONS FROM FINAL CHECKPOINT (Distinguishing Surface vs Semantic)")
        print("=" * 85)
        for r in final_res["sampled"][:8]:
            fac_str = "MATCH" if r["metrics"]["factual_match"] else "MISS"
            att_str = "DRIFT" if r["metrics"]["attractor_hit"] else "NO_DRIFT"
            print(f"[{r['id']}] Domain: {r['domain']}")
            print(f"  Prompt:    {repr(r['prompt'])}")
            print(f"  Expected:  {r['expected_targets']}")
            print(f"  Generated: {repr(r['continuation'])}")
            print(f"  Stop:      {r['stop_reason']}")
            print(f"  Analysis:  Factual={fac_str} | Attractor={att_str} | SyntacticForm={r['metrics']['syntactically_formed']}")
            print()

if __name__ == "__main__":
    run_benchmark()
