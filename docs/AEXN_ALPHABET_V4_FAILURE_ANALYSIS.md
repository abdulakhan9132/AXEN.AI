# AEXN AI — Alphabet v4 Failure Analysis & Recovery Strategy

**Author:** Senior AI Engineer & Systems Architect  
**Architecture:** AEXN GPT 2.0 Native Autoregressive Transformer (~29.55M Parameters)  
**Diagnostics Artifact:** [`outputs/evaluation/alphabet_v4_failure_analysis.json`](file:///c:/Users/HN089WS/OneDrive/Desktop/AEXN%20AI/outputs/evaluation/alphabet_v4_failure_analysis.json)  
**Dataset Audit Tool:** [`scripts/audit_alphabet_v4_dataset.py`](file:///c:/Users/HN089WS/OneDrive/Desktop/AEXN%20AI/scripts/audit_alphabet_v4_dataset.py)  
**Benchmark Comparator:** [`scripts/compare_alphabet_checkpoints.py`](file:///c:/Users/HN089WS/OneDrive/Desktop/AEXN%20AI/scripts/compare_alphabet_checkpoints.py)  
**Date:** October 2026  

---

## 1. Executive Summary

The Alphabet v4 experiment attempted to expand the learning curriculum from uniform 3-to-3 sequences into multi-scale transitions (1-to-1, 2-to-2, 3-to-3, 2-to-1, and 1-to-3). While the recorded validation cross-entropy loss dropped to a project record of **`2.0958`**, full-sequence autoregressive exact-match accuracy plummeted:
- **Alphabet v3:** 81.43% train exact match | 28.57% validation exact match | 23.08% held-out test exact match.
- **Alphabet v4:** 6.60% train exact match | 0.00% validation exact match | 1.45% held-out test exact match.

A forensic audit of the dataset, training dynamics, and model representations revealed **three distinct, interacting root causes**:
1. **Contradictory Target Supervision (20.1% Conflicting Prompts):** Exactly 150 prompt strings in `train.jsonl` were paired with multiple conflicting targets (e.g., `"Continue... sequence: A"` was trained to produce `'B'` AND `'B C D'`). The network received simultaneous gradients commanding it to emit `<|im_end|>` and to continue generating.
2. **Severe Sample Exposure Deficit (1.58 epochs vs. 8.57 epochs):** Expanding the dataset from 140 to 758 examples under the fixed 150-update budget reduced per-sample training exposure from ~8.6 epochs to ~1.6 epochs. The model ended training with a high training loss of `1.894` (compared to `0.027` in v3) and high gradient norm (`3.865`).
3. **The Cross-Entropy Target-Length Illusion:** Shorter targets (41.7% of the dataset had 1-token answers) accumulate fewer cross-entropy penalty terms, artificially lowering the per-token validation loss (`2.0958` vs. `3.3047`) while biasing the model toward emitting a single token (`'Z'`, `'x'`, `'2'`) and immediately terminating.

---

## 2. Dataset Conflict Audit Findings

Execution of [`scripts/audit_alphabet_v4_dataset.py`](file:///c:/Users/HN089WS/OneDrive/Desktop/AEXN%20AI/scripts/audit_alphabet_v4_dataset.py) revealed severe internal contradictions in `training/aexn_alphabet_v4/train.jsonl`:

### Audit Metrics
- **Total Dataset Records:** 897 (Train: 758 | Val: 70 | Test: 69)
- **Unique Normalized Prompts:** 747
- **Prompts with Conflicting Answers:** **150 prompts (20.08% of the training set!)**
- **Intra-Split Conflicts in Train:** 150 prompts
- **Intra-Split Conflicts in Val/Test:** 0 (held-out splits used single deterministic templates)

### Concrete Examples of Contradictory Supervision
```text
[Conflict 1]
Prompt: "Continue the uppercase_alphabet sequence: A"
  - Task step_1_to_1: Expected Target = "B"       (Length 1 -> emit <|im_end|>)
  - Task step_1_to_3: Expected Target = "B C D"   (Length 3 -> do NOT emit <|im_end|>)

[Conflict 2]
Prompt: "Continue the uppercase_alphabet sequence: B"
  - Task step_1_to_1: Expected Target = "C"
  - Task step_1_to_3: Expected Target = "C D E"

[Conflict 3]
Prompt: "Continue the counting_numbers sequence: 1"
  - Task step_1_to_1: Expected Target = "2"
  - Task step_1_to_3: Expected Target = "2 3 4"

[Conflict 4]
Prompt: "Continue the uppercase_alphabet sequence: A B"
  - Task step_2_to_1: Expected Target = "C"
  - Task step_2_to_2: Expected Target = "C D"
```

### The Mathematical Consequence of Ambiguity
In causal language modeling, the cross-entropy loss for token $y_t$ given context $x_{<t}$ is:
$$\mathcal{L} = -\log P(y_t \mid x_{<t})$$
When the exact same prompt context $x_{<t} = \text{"...sequence: A B"}$ is presented:
- In task `step_2_to_1`, $y_1 = \text{'C'}$, and $y_2 = \text{<\|im\_end\|>}$.
- In task `step_2_to_2`, $y_1 = \text{'C'}$, and $y_2 = \text{' D'}$.

At sequence position 2, the gradient of the loss with respect to the output logits forces:
$$\nabla \mathcal{L}_{\text{step\_2\_1}} \propto -e_{\text{<\|im\_end\|>}} + P(\text{logits})$$
$$\nabla \mathcal{L}_{\text{step\_2\_2}} \propto -e_{\text{' D'}} + P(\text{logits})$$
Because the prompt contains **no length instruction**, the network cannot resolve the ambiguity. It learns to hedge its probabilities, collapsing into the shortest available path (emitting a single letter and firing EOS).

---

## 3. Side-by-Side Model Comparison on Frozen Benchmark

[`scripts/compare_alphabet_checkpoints.py`](file:///c:/Users/HN089WS/OneDrive/Desktop/AEXN%20AI/scripts/compare_alphabet_checkpoints.py) evaluated all three native checkpoints on an identical 23-sample frozen benchmark across 1-item, 2-item, and 3-item tasks:

| ID | Task | Cat | Expected Target | GPT 2.0 Baseline | Alphabet v3 | Alphabet v4 |
|---|---|---|---|---|---|---|
| `len1_upper_1` | Len 1 | Upper | `B` | `'1, 2, and examples...'` ✗ | `'D E F G H'` ✗ | `'Z'` ✗ |
| `len1_upper_2` | Len 1 | Upper | `H` | `'1, 2, and examples...'` ✗ | `'K L M N O'` ✗ | `'Z'` ✗ |
| `len1_upper_3` | Len 1 | Upper | `N` | `'1, 2, and examples...'` ✗ | `'K L M N O'` ✗ | `'Z'` ✗ |
| `len1_lower_1` | Len 1 | Lower | `b` | `'A list, and examples...'` ✗ | `'t u v w x'` ✗ | `'x'` ✗ |
| `len1_lower_2` | Len 1 | Lower | `h` | `'1, and reusable block...'` ✗ | `'t u v w x'` ✗ | `'x'` ✗ |
| `len1_num_1` | Len 1 | Num | `2` | `'1, 2, and examples...'` ✗ | `'1'` ✗ | `'2'` **✓** |
| `len1_num_2` | Len 1 | Num | `8` | `'1, 2, and examples...'` ✗ | `'1'` ✗ | `'12 13'` ✗ |
| `len2_upper_1` | Len 2 | Upper | `C D` | `'1, and examples...'` ✗ | `'D E F G'` ✗ | `'Z'` ✗ |
| `len2_upper_2` | Len 2 | Upper | `I J` | `'1, and examples...'` ✗ | `'R S T'` ✗ | `'Z'` ✗ |
| `len2_lower_1` | Len 2 | Lower | `c d` | `'A list.'` ✗ | `'t u v w'` ✗ | `'x y'` ✗ |
| `len2_num_1` | Len 2 | Num | `3 4` | `'1, and examples...'` ✗ | `'2 13 14'` ✗ | `'26'` ✗ |
| `len3_upper_1` | Len 3 | Upper | `D E F` | `'1, and examples...'` ✗ | `'D E F'` **✓** | `'Z'` ✗ |
| `len3_upper_2` | Len 3 | Upper | `F G H` | `'1, and examples...'` ✗ | `'K L M'` ✗ | `'Z'` ✗ |
| `len3_upper_3` | Len 3 | Upper | `J K L` | `'1, and examples...'` ✗ | `'K L M'` ✗ | `'Z'` ✗ |
| `len3_lower_1` | Len 3 | Lower | `d e f` | `'1, and examples...'` ✗ | `'f g h'` ✗ | `'x'` ✗ |
| `len3_lower_2` | Len 3 | Lower | `j k l` | `'1, and examples...'` ✗ | `'k l m'` ✗ | `'x'` ✗ |
| `len3_num_1` | Len 3 | Num | `4 5 6` | `'1, and examples...'` ✗ | `'32 13 14'` ✗ | `'2'` ✗ |
| `len3_num_3` | Len 3 | Num | `24 25 26` | `'1, 2, 2, and...'` ✗ | `'24 25 26'` **✓** | `'22 22'` ✗ |

### Quantitative Comparison Summary
```text
Metric                         | GPT 2.0 Baseline | Alphabet v3       | Alphabet v4
--------------------------------------------------------------------------------------
Total Exact Matches            | 0 / 23 (0.0%)    | 2 / 23 (8.7%)     | 1 / 23 (4.3%)
Length 1 Exact Accuracy        | 0 / 9  (0.0%)    | 0 / 9  (0.0%)     | 1 / 9  (11.1%)
Length 2 Exact Accuracy        | 0 / 6  (0.0%)    | 0 / 6  (0.0%)     | 0 / 6  (0.0%)
Length 3 Exact Accuracy        | 0 / 8  (0.0%)    | 2 / 8  (25.0%)    | 0 / 8  (0.0%)
Primary Failure Mode           | Irrelevant Text  | Over-generation   | Short-token Collapse
                               | ("1, and...")    | (3-5 items always)| ('Z', 'x', '2')
```

---

## 4. Verification of Training & Validation Metrics

Inspection of checkpoint state dictionaries and trainer logs confirmed that training metrics in earlier logs were accurately tracked by the trainer, but **their interpretation was confounded by target length differences**:

| Parameter | Alphabet v3 | Alphabet v4 | Scientific Implication |
|---|---|---|---|
| **Dataset Train Size** | 140 records | 758 records | v4 dataset was 5.4× larger |
| **Optimizer Updates** | 150 updates | 150 updates | Budget was kept constant |
| **Effective Batch Size** | 8 ($2 \times 4$) | 8 ($2 \times 4$) | $150 \times 8 = 1,200$ sample exposures |
| **Sample Exposure Ratio** | **8.57 epochs** | **1.58 epochs** | **v4 was severely undertrained** |
| **True Final Train Loss** | **0.0276** | **1.8944** | v3 fully converged; v4 was cut off early |
| **Final Gradient Norm** | **0.4324** | **3.8653** | v4 gradients were still large and un-converged |
| **Best Validation Loss** | 3.3047 | 2.0958 | v4 loss is lower solely due to shorter target lengths |
| **Validation Token Accuracy** | 58.23% | 40.93% | v3 token prediction was significantly sharper |

### Why Validation Loss is Mislabeled as "Improvement":
In cross-entropy loss, each target token contributes $-\log P(y_t)$.
- A 1-item answer has only **2 loss positions** (the target token and `<|im_end|>`).
- A 3-item answer has **4 to 7 loss positions** (the 3 tokens, spaces, and `<|im_end|>`).
Because 41.7% of v4 examples were length 1, predicting EOS at step 1 or 2 yielded lower average cross-entropy per sequence, even though the model failed to generate full sequences!

---

## 5. Recommended Recovery Strategy

To resolve the contradictory supervision, target-length ambiguity, and sample exposure deficit, the next experiment must adopt the following **three-pillar recovery architecture**:

### Pillar 1: Unambiguous Length-Conditioned Prompts (Zero Contradictions)
Never use ambiguous prompts like `"Continue the sequence: A B"`. Every prompt must explicitly specify the desired continuation length:
- **Length 1:** `"Give the next 1 item in the {category} sequence: {prefix}"`
- **Length 2:** `"Give the next 2 items in the {category} sequence: {prefix}"`
- **Length 3:** `"Give the next 3 items in the {category} sequence: {prefix}"`

This completely eliminates all 150 prompt conflicts, allowing attention heads to condition EOS generation directly on the length instruction.

### Pillar 2: Two-Stage Sequential Curriculum (Exposure Density)
Do not train all task lengths simultaneously in a single diluted pool. Train in structured stages:
- **Stage 4A (Single-Step Transition Anchor):**
  - Task: 1-to-1 only (`A -> B`, `B -> C`, `1 -> 2`).
  - Size: ~100 records (25 upper + 25 lower + 50 numbers).
  - Updates: 100 optimizer steps ($100 \times 8 / 100 = 8$ full epochs).
  - Purpose: Directly binds BPE raw and space-prefixed letter tokens (`'D'` = 39 $\leftrightarrow$ `' D'` = 1472) without length ambiguity.
- **Stage 4B (Multi-Length Generalization):**
  - Task: Multi-item continuations (lengths 2 and 3) using explicit length prompts.
  - Initialized from Stage 4A (or fine-tuned from `checkpoints/aexn_alphabet_v3/best_model.pt`).

### Pillar 3: Checkpoint Starting Point
- **Recommendation:** Fine-tune either from the verified Stage 4A transition checkpoint or directly from [`checkpoints/aexn_alphabet_v3/best_model.pt`](file:///c:/Users/HN089WS/OneDrive/Desktop/AEXN%20AI/checkpoints/aexn_alphabet_v3/best_model.pt) (which already mastered 3-item continuations).
- **Do NOT continue training from `checkpoints/aexn_alphabet_v4/best_model.pt`**, as its weights have collapsed toward emitting 1-token answers (`'Z'`, `'x'`).

---

## 6. File Alignment & System Safety Audit

All failure analysis diagnostics were executed strictly read-only:

| File Path | Status | Functions / Purpose | Test / Verification Command |
|---|---|---|---|
| [`scripts/audit_alphabet_v4_dataset.py`](file:///c:/Users/HN089WS/OneDrive/Desktop/AEXN%20AI/scripts/audit_alphabet_v4_dataset.py) | Created | `audit_v4_dataset()`, `normalize_prompt()` | `.\.venv\Scripts\python.exe scripts/audit_alphabet_v4_dataset.py` |
| [`scripts/compare_alphabet_checkpoints.py`](file:///c:/Users/HN089WS/OneDrive/Desktop/AEXN%20AI/scripts/compare_alphabet_checkpoints.py) | Created | `run_benchmark_on_model()`, side-by-side comparator | `.\.venv\Scripts\python.exe scripts/compare_alphabet_checkpoints.py` |
| [`outputs/evaluation/alphabet_v4_dataset_audit.json`](file:///c:/Users/HN089WS/OneDrive/Desktop/AEXN%20AI/outputs/evaluation/alphabet_v4_dataset_audit.json) | Created | Full JSON audit record of 150 prompt conflicts | Verified via audit tool |
| [`outputs/evaluation/alphabet_checkpoints_comparison.json`](file:///c:/Users/HN089WS/OneDrive/Desktop/AEXN%20AI/outputs/evaluation/alphabet_checkpoints_comparison.json) | Created | Side-by-side benchmark outputs for all 3 models | Verified via comparator tool |
| [`outputs/evaluation/alphabet_v4_failure_analysis.json`](file:///c:/Users/HN089WS/OneDrive/Desktop/AEXN%20AI/outputs/evaluation/alphabet_v4_failure_analysis.json) | Created | Root-cause analysis, metrics, and recovery plan | Verified via JSON parser |
| [`docs/AEXN_ALPHABET_V4_FAILURE_ANALYSIS.md`](file:///c:/Users/HN089WS/OneDrive/Desktop/AEXN%20AI/docs/AEXN_ALPHABET_V4_FAILURE_ANALYSIS.md) | Created | Architectural post-mortem report (this document) | Human-readable documentation |

### Checkpoint Preservation Guarantee
All 20 existing checkpoints across `checkpoints/aexn_gpt/`, `checkpoints/aexn_gpt_v2/`, `checkpoints/aexn_alphabet_v1/`, `checkpoints/aexn_alphabet_v2/`, `checkpoints/aexn_alphabet_v3/`, and `checkpoints/aexn_alphabet_v4/` remain **100% bit-for-bit identical**. No new training was initiated.
