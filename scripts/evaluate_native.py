"""
scripts/evaluate_native.py
==========================
Neural Evaluation CLI for Native AEXN Transformer.
Created for AEXN AI.

Evaluates raw generative capabilities of the native neural model directly,
bypassing all deterministic tool hooks, fallback handlers, and hardcoded responses.

Features 4 explicit evaluation modes:
1. 'prose': Prose completion after pretraining (causal sentence completion).
2. 'conversation': Canonical conversation after SFT (USER/ASSISTANT formatting, role boundaries).
3. 'factual': Unseen factual questions (probing knowledge + top-10 probability distributions).
4. 'quality': Repetition, empty line, and malformed-word detection.
"""

import argparse
import hashlib
import os
from pathlib import Path
import re
import sys
from typing import List, Dict, Any, Tuple, Optional

# Ensure project root in sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")

import torch
import torch.nn.functional as F
from axen.model.transformer import AEXNTransformer, CONTEXT_LENGTH
from axen.model.tokenizer import AEXNTokenizer
from axen.model.generation import sample_next_token

PROSE_COMPLETION_PROMPTS = [
    "The sun rises in the",
    "Water is a chemical",
    "A computer is an electronic",
    "Python is a programming",
    "The human brain is responsible for",
    "Gravity causes objects to",
    "An algorithm is a series of",
]

CANONICAL_CONVERSATION_PROMPTS = [
    "USER: Hello\nASSISTANT:",
    "USER: Can you explain how a computer works?\nASSISTANT:",
    "USER: What is the purpose of an algorithm?\nASSISTANT:",
    "USER: Tell me about the water cycle.\nASSISTANT:",
]

FACTUAL_QUESTION_PROMPTS = [
    "USER: What is water?\nASSISTANT:",
    "USER: What is RAM?\nASSISTANT:",
    "USER: What is Python?\nASSISTANT:",
    "USER: Why does ice float on water?\nASSISTANT:",
    "USER: What does an operating system do?\nASSISTANT:",
    "USER: What is gravity?\nASSISTANT:",
]

QUALITY_PROBES = [
    "Science is",
    "To build a software application,",
    "USER: Hello\nASSISTANT:",
    "USER: What is a computer?\nASSISTANT:",
]


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


TOPIC_KEYWORDS = {
    "The sun rises in the": ["east", "morning", "sky", "day", "horizon", "dawn", "solar"],
    "Water is a chemical": ["compound", "substance", "hydrogen", "oxygen", "liquid", "molecule", "h2o"],
    "A computer is an electronic": ["device", "machine", "system", "programmable", "processor", "hardware"],
    "Python is a programming": ["language", "code", "interpreted", "scripting", "software", "syntax"],
    "In modern science,": ["research", "theory", "discovery", "experiments", "technology", "physics", "biology"],
    "The human brain is responsible for": ["thought", "memory", "control", "cognition", "emotions", "nervous", "processing"],
    "An algorithm is a step-by-step": ["procedure", "process", "instruction", "method", "sequence", "set"],
}

FACTUAL_TARGETS = {
    "USER: What is water?\nASSISTANT:": ["hydrogen", "oxygen", "compound", "h2o", "liquid", "substance"],
    "USER: What is RAM?\nASSISTANT:": ["random", "access", "memory", "storage", "volatile", "speed"],
    "USER: What is Python?\nASSISTANT:": ["programming", "language", "code", "software", "high-level"],
    "USER: Why does ice float on water?\nASSISTANT:": ["density", "less dense", "expansion", "structure", "hydrogen bonds"],
    "USER: What does an operating system do?\nASSISTANT:": ["manages", "hardware", "software", "resources", "system", "programs"],
    "USER: What is gravity?\nASSISTANT:": ["force", "attraction", "mass", "matter", "pull", "acceleration"],
}


def compute_detailed_metrics(token_ids: List[int], text: str) -> Dict[str, Any]:
    if not token_ids:
        return {
            "unique_ratio": 1.0,
            "bigram_repeat": 0.0,
            "newlines": 0,
            "quotes": 0,
            "role_tags": 0,
            "malformed_repeats": 0,
            "char_repeat_runaways": 0,
        }

    total = len(token_ids)
    unique_ratio = len(set(token_ids)) / total

    # Bigram repetition
    if total >= 2:
        bigrams = [tuple(token_ids[i : i + 2]) for i in range(total - 1)]
        bigram_repeats = len(bigrams) - len(set(bigrams))
        bigram_repeat_ratio = bigram_repeats / max(1, len(bigrams))
    else:
        bigram_repeat_ratio = 0.0

    newlines = token_ids.count(202)
    quotes = text.count('"') + text.count("'")
    role_tags = sum(text.count(tag) for tag in ["User:", "Agent:", "USER:", "ASSISTANT:"])

    # Detect character-level runaway repeats (e.g., 'aaaa', '....', '----')
    char_repeat_runaways = len(re.findall(r"(.)\1{4,}", text))

    # Detect malformed word repetitions
    words = re.findall(r"\b\w+\b", text.lower())
    malformed_repeats = sum(1 for i in range(len(words) - 1) if words[i] == words[i + 1])

    return {
        "unique_ratio": round(unique_ratio, 4),
        "bigram_repeat": round(bigram_repeat_ratio, 4),
        "newlines": newlines,
        "quotes": quotes,
        "role_tags": role_tags,
        "malformed_repeats": malformed_repeats,
        "char_repeat_runaways": char_repeat_runaways,
    }


def evaluate_five_pillars(prompt: str, generated_text: str, metrics: Dict[str, Any]) -> Dict[str, float]:
    """
    Computes scores (0.0 to 10.0) across the 5 language generation pillars:
    1. Sentence Coherence
    2. Repetition Rate (reported as percentage and 0-10 score)
    3. Basic Grammatical Completeness
    4. Topic Relevance
    5. Factual Accuracy
    """
    text_stripped = generated_text.strip()
    words = re.findall(r"\b\w+\b", text_stripped.lower())

    # 1. Repetition Rate
    rep_pct = round((1.0 - metrics["unique_ratio"]) * 100, 1)
    rep_score = max(0.0, min(10.0, 10.0 * (1.0 - metrics["bigram_repeat"])))
    if metrics["char_repeat_runaways"] > 0 or metrics["quotes"] > 10:
        rep_score = min(rep_score, 1.0)

    # 2. Sentence Coherence
    coherence = 10.0
    if metrics["char_repeat_runaways"] > 0:
        coherence -= 5.0
    if metrics["quotes"] >= 5:
        coherence -= min(5.0, metrics["quotes"] * 0.5)
    if metrics["bigram_repeat"] > 0.5:
        coherence -= 4.0
    if metrics["malformed_repeats"] > 2:
        coherence -= 2.0
    if len(words) < 3:
        coherence -= 3.0
    coherence = max(0.0, min(10.0, round(coherence, 1)))

    # 3. Basic Grammatical Completeness
    grammar = 0.0
    dangling_ends = ["and", "the", "of", "to", "in", "with", "for", "a", "an", "that", ","]
    ends_dangling = any(text_stripped.lower().endswith(d) for d in dangling_ends)
    has_terminal_punct = any(text_stripped.endswith(p) for p in [".", "!", "?", '."'])

    if has_terminal_punct:
        grammar += 5.0
    if not ends_dangling and len(words) >= 4:
        grammar += 3.0
    if metrics["char_repeat_runaways"] == 0 and metrics["quotes"] <= 2:
        grammar += 2.0
    if metrics["bigram_repeat"] > 0.6:
        grammar = min(grammar, 2.0)
    grammar = max(0.0, min(10.0, round(grammar, 1)))

    # 4. Topic Relevance
    rel_score = 0.0
    matched_prompt = None
    for p_key, targets in TOPIC_KEYWORDS.items():
        if p_key in prompt or prompt in p_key:
            matched_prompt = targets
            break
    if matched_prompt:
        hits = sum(1 for t in matched_prompt if t in text_stripped.lower())
        rel_score = min(10.0, round((hits / max(1, min(len(matched_prompt), 3))) * 10.0, 1))
    else:
        p_words = set(re.findall(r"\b\w+\b", prompt.lower())) - {"the", "a", "an", "is", "in", "for", "by", "of", "to", "user", "assistant"}
        hits = sum(1 for w in words if w in p_words)
        rel_score = min(10.0, round(hits * 2.5, 1))

    # 5. Factual Accuracy
    factual_score = 0.0
    matched_facts = None
    for f_key, facts in FACTUAL_TARGETS.items():
        if f_key in prompt or prompt in f_key:
            matched_facts = facts
            break
    if matched_facts:
        f_hits = sum(1 for f in matched_facts if f in text_stripped.lower())
        factual_score = min(10.0, round((f_hits / max(1, min(len(matched_facts), 3))) * 10.0, 1))
    else:
        factual_score = round(0.5 * coherence + 0.5 * rel_score, 1)

    return {
        "coherence": coherence,
        "repetition_pct": rep_pct,
        "repetition_score": round(rep_score, 1),
        "grammar": grammar,
        "topic_relevance": rel_score,
        "factual_accuracy": factual_score,
    }


def get_top10_next_tokens(
    model: AEXNTransformer,
    tokenizer: AEXNTokenizer,
    prompt_ids: List[int],
    device: torch.device,
) -> List[Tuple[int, float, str]]:
    """Compute top-10 next-token probabilities right after prompt tokens."""
    model.eval()
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits, _ = model(inp)
        next_token_logits = logits[0, -1, :]
        probs = F.softmax(next_token_logits, dim=-1)
        top10_probs, top10_ids = torch.topk(probs, 10)

    results = []
    for p, tid in zip(top10_probs, top10_ids):
        tid_int = int(tid.item())
        p_val = float(p.item())
        dec = tokenizer.decode([tid_int], skip_special_tokens=False)
        results.append((tid_int, p_val, dec))
    return results


def generate_trace(
    model: AEXNTransformer,
    tokenizer: AEXNTokenizer,
    prompt: str,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    stop_sequences: List[str] = None,
    seed: Optional[int] = None,
    device: torch.device = torch.device("cpu"),
) -> Tuple[str, str, List[int], Dict[str, Any], Dict[str, float], List[Tuple[int, float, str]]]:
    """Autoregressive generation capturing trace, top-10 next tokens, and five pillars."""
    if seed is not None:
        torch.manual_seed(seed)

    model.eval()
    prompt_ids = tokenizer.encode(prompt)
    ctx_len = getattr(model, "context_length", CONTEXT_LENGTH)
    if len(prompt_ids) > ctx_len - 4:
        prompt_ids = prompt_ids[-(ctx_len - 4):]

    top10 = get_top10_next_tokens(model, tokenizer, prompt_ids, device)

    if stop_sequences is None:
        stop_sequences = ["\nUSER:", "\nUser:", "\nAgent:", "\nASSISTANT:", "<pad>", "<EOS>"]

    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated_ids: List[int] = []
    stop_reason = f"Max Tokens Reached ({max_new_tokens})"

    with torch.no_grad():
        for _ in range(max_new_tokens):
            if input_tensor.shape[1] >= ctx_len:
                input_tensor = input_tensor[:, -(ctx_len - 1):]

            logits, _ = model(input_tensor)
            next_logits = logits[0, -1, :]

            next_token = sample_next_token(
                logits=next_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                generated_ids=generated_ids,
            )

            if next_token == tokenizer.eos_token_id:
                stop_reason = "EOS Token (id=3)"
                break

            generated_ids.append(next_token)
            input_tensor = torch.cat([input_tensor, torch.tensor([[next_token]], device=device)], dim=1)

            curr_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
            hit_stop = False
            for sseq in stop_sequences:
                if sseq in curr_text:
                    stop_reason = f"Role/Boundary Delimiter ('{sseq.strip()}')"
                    hit_stop = True
                    break
            if hit_stop:
                break

    output_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    metrics = compute_detailed_metrics(generated_ids, output_text)
    pillars = evaluate_five_pillars(prompt, output_text, metrics)
    return output_text, stop_reason, generated_ids, metrics, pillars, top10


def run_single_pass(
    model: AEXNTransformer,
    tokenizer: AEXNTokenizer,
    mode: str,
    device: torch.device,
    temperature: float,
    top_p: float,
    seed: Optional[int],
    max_tokens: int,
    pass_label: str,
) -> Dict[str, Any]:
    modes_to_run = []
    if mode in ("all", "prose"):
        modes_to_run.append(("MODE 1: PROSE COMPLETION AFTER PRETRAINING", PROSE_COMPLETION_PROMPTS, False))
    if mode in ("all", "conversation"):
        modes_to_run.append(("MODE 2: CANONICAL CONVERSATION AFTER SFT", CANONICAL_CONVERSATION_PROMPTS, False))
    if mode in ("all", "factual"):
        modes_to_run.append(("MODE 3: UNSEEN FACTUAL QUESTIONS", FACTUAL_QUESTION_PROMPTS, True))
    if mode in ("all", "quality"):
        modes_to_run.append(("MODE 4: REPETITION AND MALFORMED-WORD DETECTION", QUALITY_PROBES, False))

    print(f"\n{'=' * 75}")
    print(f"DECODING PASS: {pass_label} (Temp={temperature}, TopP={top_p}, Seed={seed})")
    print(f"{'=' * 75}")

    all_pillars = []
    for suite_name, prompts, show_top10 in modes_to_run:
        print(f"\n{'-' * 75}\n{suite_name}\n{'-' * 75}")
        for idx, prompt in enumerate(prompts, 1):
            out, stop_reason, gen_ids, metrics, pillars, top10 = generate_trace(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                device=device,
            )
            all_pillars.append(pillars)
            print(f"\n[{idx}/{len(prompts)}] Prompt: {repr(prompt)}")
            if show_top10:
                top5_str = " | ".join([f"{repr(dec)}(p={p:.3f}, id={tid})" for tid, p, dec in top10[:5]])
                print(f"  Top-5 Next Tokens:   {top5_str}")
            print(f"  Generated Output:    {repr(out)}")
            print(f"  Stop Reason:         {stop_reason}")
            print(f"  Pillars [0-10]:      Coherence={pillars['coherence']} | RepetitionRate={pillars['repetition_pct']}% "
                  f"| Grammar={pillars['grammar']} | TopicRelevance={pillars['topic_relevance']} | FactualAccuracy={pillars['factual_accuracy']}")

    avg_coherence = sum(p["coherence"] for p in all_pillars) / max(1, len(all_pillars))
    avg_rep_pct = sum(p["repetition_pct"] for p in all_pillars) / max(1, len(all_pillars))
    avg_grammar = sum(p["grammar"] for p in all_pillars) / max(1, len(all_pillars))
    avg_relevance = sum(p["topic_relevance"] for p in all_pillars) / max(1, len(all_pillars))
    avg_factual = sum(p["factual_accuracy"] for p in all_pillars) / max(1, len(all_pillars))

    return {
        "coherence": avg_coherence,
        "repetition_pct": avg_rep_pct,
        "grammar": avg_grammar,
        "topic_relevance": avg_relevance,
        "factual_accuracy": avg_factual,
    }


def evaluate_checkpoint(
    ckpt_path: Path,
    mode: str,
    device: torch.device,
    max_tokens: int = 64,
) -> Dict[str, Any]:
    print("=" * 75)
    print("AEXN AI — NATIVE NEURAL MODEL GENERATION EVALUATION")
    print("=" * 75)
    print(f"Checkpoint Path:     {ckpt_path}")
    if ckpt_path.exists():
        print(f"Checkpoint SHA-256:  {compute_sha256(ckpt_path)}")
    print(f"Evaluation Mode:     {mode.upper()}")
    print(f"Inference Device:    {device.type.upper()}")
    print(f"Max New Tokens:      {max_tokens}")
    print("=" * 75)

    model = AEXNTransformer(bias=True).to(device)
    tokenizer = AEXNTokenizer()

    if ckpt_path.exists():
        model.load_weights(ckpt_path, map_location=str(device))
        print(f"Successfully loaded weights from {ckpt_path}")
    else:
        print("Warning: Running on fresh uninitialized weights.")

    # 1. Deterministic Greedy Decoding (temperature=0.0)
    greedy_results = run_single_pass(
        model=model,
        tokenizer=tokenizer,
        mode=mode,
        device=device,
        temperature=0.0,
        top_p=1.0,
        seed=42,
        max_tokens=max_tokens,
        pass_label="DETERMINISTIC GREEDY (temp=0.0)",
    )

    # 2. Fixed-Seed Temperature / Top-P Sampling (temperature=0.7, top_p=0.9, seed=42)
    sampled_results = run_single_pass(
        model=model,
        tokenizer=tokenizer,
        mode=mode,
        device=device,
        temperature=0.7,
        top_p=0.9,
        seed=42,
        max_tokens=max_tokens,
        pass_label="FIXED-SEED TEMPERATURE/TOP-P SAMPLING (temp=0.7, top_p=0.9, seed=42)",
    )

    print("\n" + "=" * 75)
    print(f"FIVE-PILLAR METRICS SUMMARY FOR: {ckpt_path.name}")
    print("=" * 75)
    print(f"  Pillar 1: Sentence Coherence [0-10]      : Greedy={greedy_results['coherence']:.2f} | Sampled={sampled_results['coherence']:.2f}")
    print(f"  Pillar 2: Repetition Rate [%] (lower=better): Greedy={greedy_results['repetition_pct']:.1f}% | Sampled={sampled_results['repetition_pct']:.1f}%")
    print(f"  Pillar 3: Grammatical Completeness [0-10]: Greedy={greedy_results['grammar']:.2f} | Sampled={sampled_results['grammar']:.2f}")
    print(f"  Pillar 4: Topic Relevance [0-10]         : Greedy={greedy_results['topic_relevance']:.2f} | Sampled={sampled_results['topic_relevance']:.2f}")
    print(f"  Pillar 5: Factual Accuracy [0-10]        : Greedy={greedy_results['factual_accuracy']:.2f} | Sampled={sampled_results['factual_accuracy']:.2f}")
    print("=" * 75)

    return {"greedy": greedy_results, "sampled": sampled_results}


def main():
    parser = argparse.ArgumentParser(description="Evaluate Native AEXN Transformer Generation")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/curriculum_stage_a_pretrain/best_model.pt",
        help="Path to checkpoint .pt",
    )
    parser.add_argument(
        "--compare-baseline",
        type=str,
        default=None,
        help="Optional path to historical baseline checkpoint for direct comparison",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["all", "prose", "conversation", "factual", "quality"],
        default="prose",
        help="Evaluation mode: prose, conversation, factual, quality, or all",
    )
    parser.add_argument("--max-tokens", type=int, default=64, help="Max new tokens to generate")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda or cpu)")
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        alt_path = Path("outputs/training/runs/basic_english_followup_20261020_v1_conditional/block_02/best_model.pt")
        if alt_path.exists():
            ckpt_path = alt_path

    # Evaluate primary checkpoint
    primary_scores = evaluate_checkpoint(ckpt_path, mode=args.mode, device=device, max_tokens=args.max_tokens)

    # Evaluate comparative baseline if provided
    if args.compare_baseline:
        base_path = Path(args.compare_baseline)
        if base_path.exists() and base_path.resolve() != ckpt_path.resolve():
            print("\n" + "#" * 75)
            print("COMPARATIVE BASELINE EVALUATION")
            print("#" * 75)
            base_scores = evaluate_checkpoint(base_path, mode=args.mode, device=device, max_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
