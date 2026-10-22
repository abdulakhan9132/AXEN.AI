# AEXN AI — Native LLM Training Guide & Engineering Manual
**Author:** Senior AI Engineer & Systems Architect  
**Architecture:** AEXN GPT 2.0 Native Autoregressive Transformer (~29.55M Parameters)  
**Hardware Profile:** NVIDIA RTX 3050 Laptop GPU (4 GB VRAM) | Windows 11 | Python 3.13 | PyTorch 2.6.0+cu124  
**Date:** October 2026  

---

## 1. Executive Summary

This engineering manual serves as the permanent architectural reference and operational guide for training, evaluating, and fine-tuning the native **AEXN GPT 2.0 Transformer**. It documents the exact system architecture, mathematical foundations of causal language modeling, tokenization nuances, the distinction between teacher forcing and autoregressive generation, checkpoint integrity protocols, and curriculum progression.

Future engineers and automated agents (Codex / Antigravity) must adhere to the design principles and safety constraints established in this document.

---

## A. Project Architecture

The AEXN LLM codebase is modularized under the `axen/` tree, strictly isolating architectural modeling, tokenization, dataset generation, training mechanics, and hardware management.

### Module Dependency Map

```
configs/aexn_gpt_v2.yaml
        │
        ▼
axen.model.foundation ◄──────── axen.model.bpe_tokenizer
        ▲
        │ (model & config)
axen.training.trainer ◄──────── axen.training.dataset (WindowDataset)
        │                               ▲
        ▼                               │
axen.training.checkpoint ──────── axen.model.instruction_data
        │
        ▼
checkpoints/aexn_alphabet_v3/
```

### Module Responsibilities

1. **`axen/model/foundation.py`**:
   - `AXENFoundationModel`: Decoder-only Transformer implementing RMSNorm pre-normalization, Rotary Positional Embeddings (RoPE), Multi-Head Causal Attention with flash/scaled dot-product attention, and SwiGLU / GELU feed-forward networks.
   - `FoundationModelConfig`: Dataclass managing architecture parameters (`vocab_size=4096`, `context_length=256`, `embedding_dim=512`, `num_layers=8`, `num_heads=8`, `ff_dim=2048`).
   - `generate()`: Autoregressive decoding supporting greedy selection (`temperature=0.0`), top-k, top-p nucleus sampling, repetition penalty, and token probability tracing.
   - `configure_optimizers()`: Configures AdamW with decoupled weight decay (decay for 2D matrices, zero decay for biases and 1D norms).

2. **`axen/model/bpe_tokenizer.py`**:
   - `AEXNTokenizer`: Byte-level Byte-Pair Encoding (BPE) tokenizer with a 4,096-token vocabulary (`data/training/aexn_bpe_v2_4096.json`).
   - Special tokens: `<PAD>=0`, `<UNK>=1`, `<BOS>=2`, `<EOS>=<|im_end|>=3`.

3. **`axen/model/instruction_data.py`**:
   - `load_instruction_splits()`: Parses and validates dataset splits (`train.jsonl`, `validation.jsonl`, `test.jsonl`), enforcing schema conformance, unique IDs, group isolation, and cross-split prompt leakage prevention.
   - `instruction_tokens(tokenizer, user, assistant)`: Tokenizes prompt and answer separately, stripping prompt EOS to prevent merge contamination at prompt/answer boundaries.

4. **`axen/training/dataset.py`**:
   - `WindowDataset`: SFT dataset generating sliding causal windows with generation alignment. Masked prompt tokens receive label `-100`, while answer tokens and trailing EOS receive true target token IDs.

5. **`axen/training/trainer.py`**:
   - `SupervisedTrainer`: Production-grade supervised trainer featuring AdamW optimization, gradient accumulation, mixed precision (`fp16`), validation loops, learning rate scheduling, and early stopping.

6. **`axen/training/checkpoint.py`**:
   - `atomic_write()`: Multi-platform atomic writing utilizing temporary files and destination replacement with a Windows permission retry loop.
   - `save_checkpoint()`: Serializes model state, config, and training metadata safely.
   - `sha256()`: Cryptographic content verification.
   - `training_lock()`: Exclusive file-based locking mechanism ensuring only one training process runs at any given time.

7. **`axen/training/evaluator.py`**:
   - `response_metrics()`: Calculates cross-entropy loss and teacher-forced token accuracy across DataLoader batches.

---

## B. What an LLM Is (And Is Not)

An autoregressive Large Language Model (LLM) is fundamentally a **statistical sequence predictor parameterized as a deep decoder-only Transformer neural network**.

- **The Transformer IS the Neural Network:** There is no separate "general intelligence" or mysterious external neural network brain required to operate the LLM. The Transformer itself is the complete neural network.
- **Mathematical Function:** Given a context sequence of $T$ tokens $x_{1:T} = (x_1, x_2, \dots, x_T)$, the Transformer computes the conditional probability distribution:
  $$P(x_{T+1} \mid x_{1:T}) = \text{Softmax}\left(\frac{W_{\text{vocab}} \cdot h_T}{\sqrt{d}}\right)$$
  where $h_T$ is the hidden state output of the final Transformer block at sequence position $T$.
- **No Latent Memory Beyond Weights:** The model possesses no runtime memory outside the weights learned during training and the explicit context window provided during inference. Sequence completion relies entirely on recognizing relational patterns embedded in parameter weights through gradient descent.

---

## C. Tokenization Principles

Tokenization is the translation layer between textual strings and discrete token IDs processed by the neural embedding matrix.

### 1. Byte-Level BPE vs. Character Tokenization
- **Character Tokenization:** Maps single characters directly to IDs (e.g., `'A' \rightarrow 65`). Vocabulary sizes are small (32–256), but sequence lengths are long.
- **Byte-Pair Encoding (BPE):** Iteratively merges frequent character pairs into subwords. AEXN uses a 4,096-token BPE dictionary (`aexn_bpe_v2_4096.json`). Common characters, numbers, and subwords receive distinct integer IDs.

### 2. Token Boundaries and Leading Whitespace
In byte-level BPE, leading spaces are part of the token itself:
- The string `"D"` is encoded as single token ID `39`.
- The string `" D"` (with leading space) is encoded as single token ID `1472`.

**Critical Inference Rule:** The training prompt template ends with a space:
```text
"USER: Continue the sequence: A B C\nASSISTANT: "
```
Because the prompt ends with a space, the first answer token `"D"` must be encoded *without* an additional leading space (`token ID 39`), whereas subsequent items are preceded by spaces (`" E"` $\rightarrow$ `1473`, `" F"` $\rightarrow$ `1474`). Inference prompts must match this boundary exactly.

### 3. Vocabulary Isolation
Never load character-level token IDs or external tokenizers (such as LLaMA or GPT-4 tiktoken) into an AEXN checkpoint. Checkpoints trained on vocabulary size 4096 will experience catastrophic weight mismatch if paired with another vocabulary.

---

## D. Causal Language Modeling Mechanics

### 1. Next-Token Prediction
During forward pass, each position $t$ predicts the token at position $t+1$:
- Input: $X = [x_1, x_2, \dots, x_{T-1}]$
- Target: $Y = [x_2, x_3, \dots, x_T]$

### 2. Causal Masking
To ensure token $t$ cannot "see into the future" during self-attention, a lower-triangular causal attention mask $M$ is applied to the attention logits:
$$M_{i, j} = \begin{cases} 0 & \text{if } i \ge j \\ -\infty & \text{if } i < j \end{cases}$$
$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right) V$$

### 3. Response-Only Supervision
In instruction fine-tuning, we do not want the model to be penalized for learning the distribution of user prompts. Prompt tokens are masked with the PyTorch ignore index:
$$\text{target}_i = -100 \quad \forall i < \text{prompt\_length}$$
Cross-entropy loss is computed exclusively over response tokens and `<|im_end|>`:
$$\mathcal{L} = -\frac{1}{N_{\text{resp}}} \sum_{i \in \text{response}} \log P(x_i \mid x_{<i})$$

---

## E. Backpropagation and the AdamW Optimizer

### 1. The AdamW Algorithm
AdamW computes adaptive learning rates for each parameter using running estimates of gradient first moments $m_t$ (mean) and second raw moments $v_t$ (uncentered variance), with decoupled weight decay:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
$$\theta_t = \theta_{t-1} - \eta_t \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1} \right)$$

### 2. Decoupled Weight Decay Implementation
In `AXENFoundationModel.configure_optimizers()`:
- **Decayed Parameters ($\lambda = 0.01$):** 2D weight matrices (linear projection layers, attention projections, embedding matrices).
- **Non-Decayed Parameters ($\lambda = 0.0$):** 1D biases and layer normalization gains ($\gamma, \beta$).

### 3. Gradient Norm Clipping
To prevent gradient explosions during sequence adaptation:
$$\|g\|_2 = \sqrt{\sum_i g_i^2}, \quad g \leftarrow g \cdot \min\left(1, \frac{\text{max\_norm}}{\|g\|_2}\right)$$
Default `max_grad_norm = 1.0`.

### 4. Learning Rate Schedule
For short sequence-learning experiments ($\le 200$ updates), aggressive cosine decay down to 10% prematurely reduces step size before sequence transitions are learned. Use a **constant learning rate ($3 \times 10^{-4}$)** or a high-floor cosine schedule (`min_lr_ratio = 0.5`).

---

## F. Teacher Forcing vs. Autoregressive Generation (Exposure Bias)

One of the most critical discoveries in LLM training is the divergence between **Teacher-Forcing Token Accuracy** and **Autoregressive Sequence Accuracy**.

```
Teacher Forcing (Training):
Context:  [USER PROMPT]  ──► Predicts D (Correct: D)
Context:  [PROMPT] + [D] ──► Predicts E (Correct: E)
Context:  [PROMPT] + [D] + [E] ──► Predicts F (Correct: F)

Autoregressive Generation (Inference):
Context:  [USER PROMPT]  ──► Generates '1' (Incorrect!)
Context:  [PROMPT] + ['1'] ──► Generates ',' (Conditioned on own error!)
Context:  [PROMPT] + ['1'] + [','] ──► Generates ' and examples...' (Cascade!)
```

### Why Teacher Forcing Can Mislead:
- In teacher forcing, the model is fed the true ground-truth prefix at every single step, regardless of what it would have generated.
- In Alphabet v1, teacher-forced token accuracy was **52.76%**, yet autonomous generation was **0.00%** correct.
- If the model makes an error at step 0 (e.g. predicting `'1'` instead of `'D'`), it enters out-of-distribution state space and loops repetitively.
- **Rule:** Never measure model sequence capabilities using teacher-forced validation loss alone. Autonomous exact-match evaluation is mandatory.

---

## G. Memorization vs. Generalization

### The 4-Sample Overfitting Diagnostic
The diagnostic test in `scripts/test_alphabet_overfit.py` verified:
```text
A B C D E -> F G H I J
a b c d e -> f g h i j
1 2 3 4 5 -> 6 7 8 9 10
cat bat -> rat mat sat
```
All 4 examples achieved 100% exact match ($loss \approx 0.003$). This proved:
1. Gradients backpropagate correctly through all 8 Transformer layers.
2. AdamW updates parameter weights as intended.
3. Decoded tokens match tokenizer expectations.

However, **memorizing these 4 examples does not constitute generalization**. If presented with `G H I`, a memorized model will still fail. Generalization requires the model to extract the abstract progression rule $+1$ across the alphabet or number line.

---

## H. Dataset Design: AEXN Alphabet v3

The v3 dataset eliminates the suffix skew that corrupted v1 and v2.

### 1. Sequence Uniformity
Every record contains exactly a 3-item prefix and a 3-item answer:
- Uppercase: `A B C` $\rightarrow$ `D E F`
- Lowercase: `a b c` $\rightarrow$ `d e f`
- Numbers: `1 2 3` $\rightarrow$ `4 5 6` up to `55 56 57` $\rightarrow$ `58 59 60`

### 2. Modulo-7 Group Partitioning
To rigorously test generalization, starting positions are split deterministically:
$$\text{remainder} = \text{start\_index} \pmod 7$$
- $\text{remainder} \in \{0, 1, 2, 3, 4\} \implies \textbf{train}$ (140 records)
- $\text{remainder} == 5 \implies \textbf{validation}$ (14 records)
- $\text{remainder} == 6 \implies \textbf{test}$ (13 records)

### 3. Isolation Guarantees
- No `group_id` crosses splits.
- No normalized prompt appears in more than one split.
- The held-out test split evaluates starting windows never seen during training (e.g., `G H I -> J K L`, `7 8 9 -> 10 11 12`).

---

## I. Strict Autoregressive Evaluation

Evaluated using `scripts/evaluate_aexn_alphabet_v3.py`:

1. **Greedy Decoding:** `temperature = 0.0` ensures deterministic, repeatable output.
2. **Exact Match (`exact_match`):** Whitespace-normalized strict string equality.
3. **First-Token Accuracy:** Validates whether step 0 predicted the correct sequence item.
4. **EOS Correctness:** Verifies that generation terminated upon generating `<|im_end|>` rather than running out of tokens.
5. **Repetition Detection:** Flags 1-gram, 2-gram, and cyclic repetition loops.
6. **Benchmark Cases:** 8 standard test cases categorized strictly as memorization vs held-out generalization.

---

## J. Checkpoint Safety and Process Concurrency

### 1. Atomic Writes
PyTorch checkpoint files must never be written directly to active checkpoint paths. If interrupted, the file becomes corrupted. `atomic_write()` writes to `<filename>.<random>.tmp` and executes an atomic `os.replace()`.

### 2. Training Locks
`training_lock()` creates and locks `outputs/training/trainer.lock` using operating-system file locks (`msvcrt.locking` on Windows, `fcntl.flock` on POSIX). If another process is training, subsequent runs immediately raise a `RuntimeError` rather than corrupting memory or GPU state.

### 3. Cryptographic Verification
SHA-256 hashes of all base checkpoints (`checkpoints/aexn_gpt_v2/best_model.pt`, etc.) are computed before and after training runs to prove zero accidental overwrites.

---

## K. Hardware Management: RTX 3050 (4 GB VRAM)

The NVIDIA RTX 3050 Laptop GPU has an exact physical limit of **4,096 MB VRAM**. Exceeding this boundary triggers a PyTorch CUDA Out-Of-Memory (`CUDA OOM`) fatal exception.

### Safe Training Parameters
| Hyperparameter | Value | Rationale |
|---|---|---|
| Precision | `fp16` | Reduces activation and weight memory by 50% |
| Batch Size | `2` | Keeps activation memory under 800 MB |
| Gradient Accumulation | `4` | Provides effective batch size of 8 without VRAM spike |
| Context Length | `256` | Bounded attention matrix memory |
| PyTorch Cache Cleanup | `torch.cuda.empty_cache()` | Clears reserved unallocated memory between phases |

Peak VRAM during full curriculum training is maintained at approximately **1.2 GB to 1.8 GB**, comfortably below the 4 GB threshold.

---

## L. Continuous Learning Curriculum Roadmap

Alphabet and number sequence completion represents Stage 1 of the structured LLM capability ladder:

```text
1. Alphabet & Numbers (Sequences & Token Continuity)
        │
        ▼
2. Word Forms & Morphemes (Spelling, Plurals, Tenses)
        │
        ▼
3. English Grammar & Syntax (POS, Agreements, Clause Structure)
        │
        ▼
4. Sentence Completion & Contextual Coherence
        │
        ▼
5. Broad Pretraining (Multi-Domain Web & Curated Corpora)
        │
        ▼
6. Instruction Alignment & Question Answering
        │
        ▼
7. Multi-Step Reasoning, Structured Tools & Autonomy
```

### Educational vs. General LLM Realities
Stages 1 through 4 are **educational and architectural verification milestones**. They confirm that the native Transformer, tokenizer, and loss formulation operate correctly. However, synthetic sequence training cannot replace the billions of diverse tokens and hundreds of GPU hours required for general conversational intelligence.

---

## M. Standard Operating Procedures for Future Sessions

When continuing work on native LLM training in this repository:

1. **Verify Environment:** Always use Python 3.13 in `.venv\Scripts\python.exe`.
2. **Check Lock:** Confirm `outputs/training/trainer.lock` is unheld before running any training script.
3. **Verify Checkpoints:** Never overwrite `checkpoints/aexn_gpt_v2/best_model.pt`. Save all new experiments in dedicated subdirectories (e.g. `checkpoints/aexn_alphabet_v3/`).
4. **Run Unit Tests:** Always execute `pytest tests/test_aexn_alphabet_v3.py -v` prior to modifying training logic.
5. **Evaluate Autoregressively:** Always verify outputs with `scripts/evaluate_aexn_alphabet_v3.py`.
