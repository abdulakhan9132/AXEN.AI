"""
scripts/diagnose_corpus_bias.py
===============================
Analyze causal_modern_v3 corpus:
- Domain balance and source provenance
- Token and phrase frequency analysis (unigram, bigram, trigram)
- Count and density of "United States" and related geographical / military entities
- Logit probe: why greedy decoding converges on "United States" after common connectors
"""

import collections
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from axen.model.transformer import AEXNTransformer
from axen.model.tokenizer import AEXNTokenizer

DATA_DIR = Path("data/training/causal_modern_v3")
TRAIN_CHUNKS = DATA_DIR / "train_causal_chunks.jsonl"
MANIFEST = DATA_DIR / "manifest.json"
CHECKPOINT_PATH = Path("checkpoints/native_english_20m_run01/final.pt")

def analyze_corpus():
    tokenizer = AEXNTokenizer()
    print("=" * 80)
    print("AEXN GPT — CAUSAL_MODERN_V3 CORPUS & CONVERGENCE DIAGNOSIS")
    print("=" * 80)

    # 1. Manifest Metrics
    if MANIFEST.exists():
        with open(MANIFEST, "r", encoding="utf-8") as f:
            manifest_data = json.load(f)
        print("\n--- 1. MANIFEST & PROVENANCE ---")
        metrics = manifest_data.get("metrics", {})
        for k, v in metrics.items():
            print(f"  {k:30s}: {v}")
        sources = manifest_data.get("sources", [])
        print("\n  Configured Sources:")
        for s in sources:
            print(f"    - {s['name']:30s} ({s.get('type')}) : {s.get('path')}")

    # 2. Token & Phrase Frequencies in train chunks (Sample first 10,000 chunks)
    print("\n--- 2. TOKEN & PHRASE FREQUENCY ANALYSIS (10,000 Chunks Sample = 2.56M Tokens) ---")
    token_counts = collections.Counter()
    bigram_counts = collections.Counter()
    trigram_counts = collections.Counter()
    total_tokens_sampled = 0
    chunks_sampled = 0
    united_states_chunk_count = 0

    us_token_ids = [tokenizer.encode(" United")[0], tokenizer.encode(" States")[0]]
    print(f"  Tokenizer ID for ' United': {us_token_ids[0]}, ' States': {us_token_ids[1]}")

    with open(TRAIN_CHUNKS, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= 10000:
                break
            chunks_sampled += 1
            data = json.loads(line)
            tokens = data.get("input_ids", [])
            total_tokens_sampled += len(tokens)
            token_counts.update(tokens)

            # Check bigrams & trigrams
            has_us = False
            for i in range(len(tokens) - 1):
                b = (tokens[i], tokens[i+1])
                bigram_counts[b] += 1
                if b == (us_token_ids[0], us_token_ids[1]):
                    has_us = True

            for i in range(len(tokens) - 2):
                t = (tokens[i], tokens[i+1], tokens[i+2])
                trigram_counts[t] += 1

            if has_us:
                united_states_chunk_count += 1

    print(f"  Sampled Chunks:            {chunks_sampled:,}")
    print(f"  Sampled Tokens:            {total_tokens_sampled:,}")
    print(f"  Chunks with 'United States': {united_states_chunk_count:,} ({united_states_chunk_count/chunks_sampled*100:.2f}%)")

    # Top 15 bigrams decoded
    print("\n  Top 15 Most Frequent Bigrams:")
    for (t1, t2), count in bigram_counts.most_common(20):
        w1 = tokenizer.decode([t1], skip_special_tokens=False)
        w2 = tokenizer.decode([t2], skip_special_tokens=False)
        print(f"    {repr(w1 + w2):25s} : {count:6d} occurrences ({count/total_tokens_sampled*100:.3f}%)")

    # Top 15 trigrams decoded
    print("\n  Top 15 Most Frequent Trigrams:")
    for (t1, t2, t3), count in trigram_counts.most_common(20):
        w = tokenizer.decode([t1, t2, t3], skip_special_tokens=False)
        print(f"    {repr(w):30s} : {count:6d} occurrences ({count/total_tokens_sampled*100:.3f}%)")

    # 3. Model Transition Probing
    print("\n--- 3. MODEL ATTRACTOR PROBE: WHY DOES GREEDY DECODING CONVERGE ON 'UNITED STATES'? ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AEXNTransformer(bias=True).to(device)
    model.load_weights(CHECKPOINT_PATH, map_location=str(device))
    model.eval()

    probe_prompts = [
        "in the",
        "of the",
        "to the",
        "and the",
        "for the",
        "The sun rises in the",
        "A computer is an electronic",
        "Water is a chemical",
        "Gravity causes objects to",
    ]

    for p in probe_prompts:
        p_ids = tokenizer.encode(p)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits, _ = model(inp)
            next_logits = logits[0, -1, :]
            probs = F.softmax(next_logits, dim=-1)
            top5_probs, top5_ids = torch.topk(probs, 5)

        print(f"\nPrompt: {repr(p)}")
        for rank, (tid, prob) in enumerate(zip(top5_ids, top5_probs), 1):
            tok_dec = tokenizer.decode([int(tid.item())], skip_special_tokens=False)
            print(f"  #{rank}: {repr(tok_dec):15s} (p = {float(prob.item()):.4f}, token_id = {int(tid.item())})")

if __name__ == "__main__":
    analyze_corpus()
