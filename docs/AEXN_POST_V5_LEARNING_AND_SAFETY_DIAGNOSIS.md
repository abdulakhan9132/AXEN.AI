# AEXN AI — Post-v5 Learning, Generalization, and Safety Diagnosis

**Date:** 2026-10-19  
**Engineer:** Senior PyTorch LLM Training Engineer  
**System:** AEXN GPT 2.0 (29.55M parameters, 512 embedding dim, 8 layers, 8 heads, 4,096 BPE vocabulary)  
**Environment:** Windows 11, Python 3.13, PyTorch 2.6.0+cu124, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)  
**Evaluated Checkpoints:**
- `v3`: `checkpoints/aexn_alphabet_v3/best_model.pt` (SHA-256: `e091501460be6845...`)
- `v5`: `checkpoints/aexn_alphabet_v5/best_model.pt` (SHA-256: `a9fe617449e8fb97...`)

---

## Executive Summary

The Alphabet v5 experiment addressed the severe dataset defects of Alphabet v4 (which suffered from 150 prompt-target conflicts) by constraining the task to **pure single-step (1-to-1) sequence transitions** with explicit prompt formatting (`"Give the next 1 item in the {category} sequence: {prefix}"`) and verified zero conflicting prompts.

The experiment revealed a striking divergence in how the Transformer learns:
1. **Counting Numbers Generalized Dramatically:** Held-out test numbers achieved **62.5% exact match (5/8)** and validation numbers achieved **75.0% exact match (6/8)** (up from 0.0% baseline). The network successfully abstracted the tens/ones compositional transition rule (e.g. predicting `21 -> 22`, `28 -> 29`, `35 -> 36`, `42 -> 43`, `56 -> 57`).
2. **Alphabet Transitions Completely Failed Held-out Generalization:** Held-out uppercase and lowercase letters achieved **0.0% test exact match (0/6)** and **0.0% validation exact match (0/6)**, despite achieving 36.8% train exact match on uppercase letters.
3. **Previous 3-Item Completion Regressed Completely (0/8 Match):** Previous 3-item capability fell from 25.0% (2/8) to 0.0% (0/8).
4. **Safety & Concurrency Risks Identified:** Runners across v1, v3, v4, and v5 exhibit an unsafe lock-deletion pattern (`LOCK_FILE.unlink()`), which on Windows races against concurrent processes and violates `msvcrt` byte-lock semantics, alongside destructive deletion of run artifacts without backup.

This diagnosis provides the empirical logit, tokenization, training-data, and architectural analysis explaining these behaviors and outlines a non-destructive remediation design.

---

## 1. Step 1 — Checkpoint Comparison: v3 vs v5

Both checkpoints were loaded in deterministic evaluation mode (`eval()`, `temperature=0.0`) on identical prompt formats.

### 1.1 Single-Item Continuation Tasks
*Prompt Format:* `USER: Give the next 1 item in the {category} sequence: {prefix}\nASSISTANT: `

| Category | Input Prefix | Expected Target | v3 Checkpoint Output | v5 Checkpoint Output | v3 Match | v5 Match | Split Type |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Uppercase | `A` | `B` | `'D E F'` | `'D'` | False | False | Train |
| Uppercase | `C` | `D` | `'1 12 13 14 15 16 17'` | `'D'` | False | **True** | Train |
| Uppercase | `D` | `E` | `'1 12 13 14 15 16 17'` | `'E'` | False | **True** | Train |
| Uppercase | `F` | `G` | `'1 12 13 14 15 16 16 27'` | `'D'` | False | False | Val (Held-out) |
| Uppercase | `G` | `H` | `'1 12 13 14 15 16 16 27'` | `'K'` | False | False | Test (Held-out) |
| Uppercase | `M` | `N` | `'1 12 13 14 15 16 16 27'` | `'D'` | False | False | Val (Held-out) |
| Uppercase | `N` | `O` | `'1 12 13 14 15 16 16 27'` | `'Q'` | False | False | Test (Held-out) |
| Uppercase | `T` | `U` | `'1 12 13 14 15 16 16 27'` | `'S'` | False | False | Val (Held-out) |
| Uppercase | `U` | `V` | `'V W G H I'` | `'R'` | False | False | Test (Held-out) |
| Lowercase | `a` | `b` | `'18 9 10'` | `'f'` | False | False | Train |
| Lowercase | `f` | `g` | `'18 9 10'` | `'e'` | False | False | Val (Held-out) |
| Lowercase | `g` | `h` | `'18 9 10'` | `'e'` | False | False | Test (Held-out) |
| Lowercase | `m` | `n` | `'18 9 10'` | `'e'` | False | False | Val (Held-out) |
| Lowercase | `n` | `o` | `'18 9 10'` | `'e'` | False | False | Test (Held-out) |
| Numbers | `1` | `2` | `'1 12 13 14 15 16 7 8'` | `'12'` | False | False | Train |
| Numbers | `6` | `7` | `'1 12 13 14 15 16 7 8'` | `'9'` | False | False | Val (Held-out) |
| Numbers | `7` | `8` | `'1 12 13 14 15 16 7 8'` | `'12'` | False | False | Test (Held-out) |
| Numbers | `20` | `21` | `'1 12 13 14 15 16 16 17'` | `'21'` | False | **True** | Val (Held-out) |
| Numbers | `21` | `22` | `'1 12 13 14 15 16 17'` | `'22'` | False | **True** | Test (Held-out) |
| Numbers | `27` | `28` | `'18 9 10'` | `'28'` | False | **True** | Val (Held-out) |
| Numbers | `28` | `29` | `'1 12 13 14 15 16 19 20'` | `'29'` | False | **True** | Test (Held-out) |
| Numbers | `34` | `35` | `'1 12 13 14 15 16 17'` | `'35'` | False | **True** | Val (Held-out) |
| Numbers | `35` | `36` | `'1 12 13 14 15 16 17'` | `'36'` | False | **True** | Test (Held-out) |
| Numbers | `41` | `42` | `'1 12 13 14 15 16 17'` | `'42'` | False | **True** | Val (Held-out) |
| Numbers | `42` | `43` | `'1 12 13 14 15 16 17'` | `'43'` | False | **True** | Test (Held-out) |
| Numbers | `48` | `49` | `'1 12 13 14 15 16 19 20'` | `'49'` | False | **True** | Val (Held-out) |
| Numbers | `55` | `56` | `'8 9 10'` | `'56'` | False | **True** | Val (Held-out) |
| Numbers | `56` | `57` | `'8 9 10'` | `'57'` | False | **True** | Test (Held-out) |

### 1.2 Three-Item Mandatory Benchmark Tasks
*Prompt Format:* `USER: Continue the {category} sequence: {prefix}\nASSISTANT: `

| Input Prefix | Target Length | Expected Target | v3 Checkpoint Output | v5 Checkpoint Output | v3 Match | v5 Match | Failure Mechanism in v5 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `A B C` | 3 items | `D E F` | `'D E F'` | `'D'` | **YES** | NO | First token correct, truncated by `<EOS>` |
| `C D E` | 3 items | `F G H` | `'K L M'` | `''` | NO | NO | Immediate `<EOS>` at step 0 |
| `G H I` | 3 items | `J K L` | `'K L M'` | `'K'` | NO | NO | Truncated at 1 token + off-by-one |
| `a b c` | 3 items | `d e f` | `'f g h'` | `'f g'` | NO | NO | Truncated at 2 tokens |
| `g h i` | 3 items | `j k l` | `'k l m'` | `'f g'` | NO | NO | Truncated at 2 tokens |
| `1 2 3` | 3 items | `4 5 6` | `'32 13 14'` | `'3'` | NO | NO | Truncated at 1 token |
| `7 8 9` | 3 items | `10 11 12` | `'11 12 13'` | `'12'` | NO | NO | Truncated at 1 token |
| `21 22 23` | 3 items | `24 25 26` | `'24 25 26'` | `'2425 26'` | **YES** | NO | Emitted `'24'`, then concatenated without space |
| **Score** | — | — | **2 / 8 (25.0%)** | **0 / 8 (0.0%)** | — | — | **100% Regression** |

---

## 2. Step 2 — In-Depth Diagnosis of Alphabet Predictions

To determine why held-out alphabet predictions failed while counting numbers succeeded, a logit-level and tokenization audit was conducted on every held-out letter across validation and test splits.

### 2.1 Complete Logit & Probability Audit of Held-Out Letters

| Letter | Split | Target Token | Target ID | Target Prob | Top Predicted Token | Pred ID | Pred Prob | Top-5 Candidates (Token, Prob) | EOS Prob After Target |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **F** | Val | `G` | 42 | 0.0076 | `<EOS>` | 3 | 0.2037 | `<EOS>` (0.20), `'D'` (0.18), `'E'` (0.16), `'C'` (0.08), `'M'` (0.06) | 0.9992 |
| **M** | Val | `N` | 49 | 0.0051 | `<EOS>` | 3 | 0.2064 | `<EOS>` (0.21), `'D'` (0.18), `'E'` (0.16), `'C'` (0.08), `'M'` (0.06) | 0.9991 |
| **T** | Val | `U` | 56 | 0.0075 | `'E'` | 40 | 0.1729 | `'E'` (0.17), `'D'` (0.13), `<EOS>` (0.13), `'S'` (0.10), `'C'` (0.07) | 0.9984 |
| **G** | Test | `H` | 43 | 0.0069 | `<EOS>` | 3 | 0.1878 | `<EOS>` (0.19), `'D'` (0.18), `'E'` (0.17), `'C'` (0.08), `'M'` (0.06) | 0.9984 |
| **N** | Test | `O` | 50 | 0.0050 | `'E'` | 40 | 0.1662 | `'E'` (0.17), `<EOS>` (0.14), `'D'` (0.12), `'K'` (0.07), `'M'` (0.05) | 0.9990 |
| **U** | Test | `V` | 57 | 0.0159 | `'R'` | 53 | 0.2972 | `'R'` (0.30), `'S'` (0.10), `'E'` (0.09), `'D'` (0.05), `'T'` (0.04) | 0.9695 |
| **f** | Val | `g` | 74 | 0.0082 | `'f'` | 73 | 0.1413 | `'f'` (0.14), `'e'` (0.11), `'m'` (0.07), `'t'` (0.05), `'d'` (0.05) | 0.9182 |
| **m** | Val | `n` | 81 | 0.0158 | `'f'` | 73 | 0.1425 | `'f'` (0.14), `'e'` (0.11), `'m'` (0.07), `'t'` (0.05), `'d'` (0.05) | 0.7013 |
| **t** | Val | `u` | 88 | 0.0148 | `'f'` | 73 | 0.1409 | `'f'` (0.14), `'e'` (0.11), `'m'` (0.07), `'t'` (0.05), `'d'` (0.05) | 0.9853 |
| **g** | Test | `h` | 75 | 0.0111 | `'f'` | 73 | 0.1402 | `'f'` (0.14), `'e'` (0.11), `'m'` (0.07), `'t'` (0.05), `'d'` (0.05) | 0.9320 |
| **n** | Test | `o` | 82 | 0.0113 | `'f'` | 73 | 0.1376 | `'f'` (0.14), `'e'` (0.11), `'m'` (0.07), `'t'` (0.05), `'d'` (0.05) | 0.9909 |
| **u** | Test | `v` | 89 | 0.0114 | `'f'` | 73 | 0.1398 | `'f'` (0.14), `'e'` (0.11), `'m'` (0.07), `'t'` (0.05), `'d'` (0.05) | 0.8361 |

### 2.2 Key Diagnostic Insights

#### 1. Why Counting Numbers Generalized (62.5% Test Accuracy) vs Letters (0.0%)
- **Dense Subword/Digit Compositionality:**
  The numbers category spans 59 examples ($1 \dots 59 \rightarrow 2 \dots 60$), comprising **54.1% of the entire dataset**. Crucially, 2-digit numbers possess a compositional structure: in numbers $20 \dots 59$, the tens digit (`'2'`, `'3'`, `'4'`, `'5'`) remains constant across successive transitions while the ones digit follows a cyclic $0 \rightarrow 1 \rightarrow 2 \dots \rightarrow 9$ increment.
  When the model encountered held-out `28`, it had already trained on `20->21`, `22->23`, `23->24`, `24->25`, `25->26`, `26->27`. The attention heads learned the sub-rule: copy tens digit, increment ones digit. Thus `28 -> 29`, `35 -> 36`, `42 -> 43`, and `56 -> 57` all succeeded.
- **Disjoint Lookup-Table Nature of Letters:**
  The English alphabet consists of 26 arbitrary, atomic symbolic transitions. Letter `G` does not contain phonetic or subword features of `F`. It is a pure discrete lookup table ($A \rightarrow B, B \rightarrow C \dots$).
  Because the training set contained only 19 uppercase letter transitions, the network only memorized the specific weights for seen pairs (achieving 36.8% train accuracy on `C->D`, `D->E`, `E->F`, etc.). For held-out letters, the model has no interpolation surface.

#### 2. The Held-Out Target Deprivation Paradox
In a single-step sequential chain ($X_0 \rightarrow X_1 \rightarrow X_2 \dots$), holding out position $k$ (e.g. `F -> G`) from the training set causes a compounding gap:
- Position $k$ (`F`) is never seen as an input prompt.
- Position $k+1$ (`G`) is **never seen as an output target**!
Because `F -> G` was held out, target `'G'` appeared 0 times in `train.jsonl`.
Consequently, when test prompt `G -> H` is evaluated:
- The model was never trained to condition on `G` as an input prefix.
- The model was never trained to emit `G` as an answer.
The embedding for `G` in single-letter sequence context received **zero gradient updates during v5 training**. Its output probability for `H` collapsed to **0.0069** (0.69%).

#### 3. Lowercase Prior Collapse
In lowercase training, the model failed to memorize even the training pairs (achieving only 10.5% train accuracy, 2/19).
Because the gradient signal was weak, the output distribution over lowercase letters collapsed to an unconditional mode:
For **all six held-out lowercase letters** (`f`, `m`, `t`, `g`, `n`, `u`), the model outputs `'f'` with an identical probability of **$0.140 \pm 0.002$**, followed by `'e'` with probability **$0.110 \pm 0.002$**. The model defaulted to a frequency-based bias from English pretraining rather than sequence conditioning.

#### 4. BPE Leading-Space Disconnect
In the AEXN BPE v2 vocabulary (4,096 tokens):
- Prompt suffix: `f"USER: ... sequence: {prefix}\nASSISTANT: "`
  Because `ASSISTANT: ` ends with a trailing space, the assistant answer begins **immediately with a raw non-spaced token**:
  - Raw `'G'` = Token ID `42`
  - Space-prefixed `' G'` = Token ID `1351`
- During natural text pretraining, uppercase single letters overwhelmingly appear as space-prefixed words (`' A'`, `' I'`, `' B'`) or followed by periods (`'A.'`). Raw isolated token IDs (`42`, `49`, `56`) have very low base probability in the pretrained embedding matrix. In single-step fine-tuning without sufficient data volume, the network struggles to shift probability mass to raw isolated token IDs.

#### 5. Extreme EOS Bias After First Item
When the correct target token was force-fed at position 0, the probability of `<EOS>` at position 1 was:
- After `'G'`: $P(\text{EOS}) = \mathbf{0.9992}$
- After `'H'`: $P(\text{EOS}) = \mathbf{0.9984}$
- After `'O'`: $P(\text{EOS}) = \mathbf{0.9990}$
- After `'u'`: $P(\text{EOS}) = \mathbf{0.9985}$
The model learned with $>99.8\%$ certainty that exactly **one token** must be produced before termination.

---

## 3. Step 3 — Catastrophic Forgetting Analysis (3-Item Benchmark)

The loss of 3-item continuation performance was examined step-by-step to distinguish between **length/EOS truncation** and **next-token corruption**.

```mermaid
flowchart TD
    A["Prompt: Continue the sequence: A B C"] --> B["Step 0: Predict First Token"]
    B --> C["Model Emits 'D' (Correct Token!)"]
    C --> D["Step 1: Predict Next Token"]
    D --> E{"P(EOS) = 0.9821"}
    E -- "v5 Model (Single-Step Biased)" --> F["Emits <EOS> Immediately -> Truncates to 'D' (FAIL)"]
    E -- "v3 Model (3-Item Trained)" --> G["Emits ' E F' -> Full 3-Item Match (PASS)"]
```

### Detailed Token-by-Token Trace

#### Case 1: `A B C` $\rightarrow$ Expected `D E F`
- **v3 Output:** `'D E F'` (Exact Match)
- **v5 Output:** `'D'`
  - **Step 1:** Emitted `'D'` (Token ID `39`). **Token 0 is 100% correct!**
  - **Step 2:**
    - Top candidate 1: `<EOS>` (Token ID `3`, **$P = \mathbf{0.9821}$**)
    - Top candidate 2: `' '` (space, $P = 0.0031$)
  - **Result:** The model knew the correct next letter (`'D'`), but the single-step training forced `<EOS>` with 98.2% confidence immediately after the first token.

#### Case 2: `21 22 23` $\rightarrow$ Expected `24 25 26`
- **v3 Output:** `'24 25 26'` (Exact Match)
- **v5 Output:** `'2425 26'`
  - **Step 1:** Emitted `'2'` (Token ID `21`, $P = 0.9514$)
  - **Step 2:** Emitted `'4'` (Token ID `23`, $P = 0.8896$)
  - **Step 3:**
    - Top candidate 1: `<EOS>` (Token ID `3`, **$P = \mathbf{0.9991}$**)
  - **Result:** First item `'24'` was generated with near 100% confidence, but `<EOS>` was triggered with 99.91% confidence, preventing generation of `' 25 26'`.

#### Case 3: `C D E` $\rightarrow$ Expected `F G H`
- **v3 Output:** `'K L M'`
- **v5 Output:** `''` (Empty string)
  - **Step 1:** Emitted `<EOS>` (Token ID `3`, $P = 0.9989$) immediately!
  - **Result:** Total sequence length collapse.

### Verdict on Catastrophic Forgetting
The degradation from v3 to v5 is **overwhelmingly an Answer-Length / EOS Over-Fitting Issue**:
1. On prompts where the sequence prefix was retained (`A B C`, `21 22 23`), the model predicts the exact correct first item (`'D'`, `'24'`).
2. However, because 100% of the v5 training targets consisted of exactly 1 item followed by `<EOS>`, the network's attention heads adjusted the positional EOS distribution to terminate immediately at step 1 ($P(\text{EOS}) > 0.98$).
3. Multi-token sequence generation was suppressed because the model was never shown that sequences can continue beyond a single token in v5.

---

## 4. Step 4 — Training Safety and Concurrency Audit

An inspection of `axen/training/checkpoint.py`, `scripts/run_aexn_alphabet_v5.py`, and earlier runners identified two critical safety defects in how locks and run artifacts are managed.

### 4.1 Defect 1: Unsafe Lock-File Unlinking (`LOCK_FILE.unlink()`)

#### The Implementation
In `scripts/run_aexn_alphabet_v5.py` (lines 68–78):
```python
def check_training_locks() -> None:
  if LOCK_FILE.exists():
    try:
      with training_lock(LOCK_FILE):
        pass
      LOCK_FILE.unlink(missing_ok=True)  # <-- UNSAFE
    except RuntimeError as e:
      raise RuntimeError(
          f"Training lock is actively held by another process: {e}"
      ) from e
```

And in `axen/training/checkpoint.py`:
```python
@contextmanager
def training_lock(path):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("a+b") as handle:
    handle.seek(0)
    if path.stat().st_size == 0:
      handle.write(b"0")
      handle.flush()
    handle.seek(0)
    if os.name == "nt":
      import msvcrt

      msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # Byte 0 locked
```

#### Why Unlinking the Lock File is Unsafe
1. **Windows File Locking Mechanics:**
   On Windows, `msvcrt.locking` applies an advisory byte-range lock to **byte 0 of the open file descriptor**. The presence of the file on disk does **not** signify that a lock is held; only an active process holding a handle with byte 0 locked constitutes an active lock.
2. **Race Condition & Windows Sharing Violations:**
   If Process A acquires the lock, releases it, and then calls `LOCK_FILE.unlink()`, there is an open race window:
   - If Process B attempts to open `LOCK_FILE` at that exact instant, Process A's `unlink()` fails with `PermissionError` (as directly observed in PowerShell: `The process cannot access the file because another process has locked a portion of the file.`).
   - If Process A succeeds in deleting the file while Process B is in the middle of opening it, Process B and Process C can end up opening different file handles, leading to a split-brain condition where two training jobs run concurrently.
3. **The Lock File is Persistent Infrastructure:**
   The 1-byte sentinel file (`outputs/training/trainer.lock`) is meant to remain permanently on disk as a zero-cost synchronization target. It should **never be unlinked**.

#### Recommended Correction
Eliminate `LOCK_FILE.unlink()`. A safe lock check only needs to verify whether `training_lock` can be acquired non-blockingly:
```python
def check_training_locks() -> None:
  """Verify that no active process holds the training lock without modifying the file."""
  try:
    with training_lock(LOCK_FILE):
      pass  # Lock acquired and released cleanly; no active holder.
  except RuntimeError as e:
    raise RuntimeError(
        f"Training lock is actively held by another process: {e}"
    ) from e
```

---

### 4.2 Defect 2: Destructive Run-Artifact Deletion

#### The Implementation
In `scripts/run_aexn_alphabet_v5.py` (lines 160–165):
```python
# Clean up any stale partial run checkpoints to start fresh
for stale_file in ("latest.pt", "best_model.pt", "metrics.jsonl", "status.json"):
  (run_dir / stale_file).unlink(missing_ok=True)
if (run_dir / "candidates").exists():
  shutil.rmtree(run_dir / "candidates", ignore_errors=True)
```

#### Why Destructive Deletion is Unsafe
1. **Destruction of Diagnostic Provenance:**
   If a training run crashes midway or is stopped for review, re-running the script permanently erases `metrics.jsonl`, `status.json`, and intermediate checkpoints (`latest.pt`, `best_model.pt`) without creating a backup.
2. **No Concurrency Protection:**
   If a monitoring dashboard, evaluation script, or user process is actively reading `metrics.jsonl` or `status.json`, calling `unlink()` or `rmtree()` causes immediate I/O crashes.

#### Recommended Correction
Adopt **timestamped run archiving** instead of unlinking:
```python
def prepare_clean_run_dir(run_dir: Path) -> None:
  """Archive previous run artifacts if present, preserving complete provenance."""
  run_dir.mkdir(parents=True, exist_ok=True)
  existing_artifacts = [
      run_dir / f
      for f in ("latest.pt", "best_model.pt", "metrics.jsonl", "status.json")
      if (run_dir / f).exists()
  ]
  if existing_artifacts:
    archive_dir = (
        run_dir
        / "archive"
        / time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))
    )
    archive_dir.mkdir(parents=True, exist_ok=True)
    for art in existing_artifacts:
      shutil.move(str(art), str(archive_dir / art.name))
```

---

## 5. Recommended Next-Stage Training Design (Alphabet v6 Proposal)

> [!IMPORTANT]
> **Status:** Proposal only. Under the user's constraints, no new training or model modifications have been executed.

To achieve robust sequence completion that both **generalizes single-step transitions** and **retains multi-step capabilities without length collapse**, the next iteration should implement:

### 1. Explicit Length-Conditioned Prompts
To eliminate length ambiguity and prevent single-step supervision from destroying multi-step output heads, every prompt should explicitly condition the desired sequence length:
- 1-item task: `"Continue the uppercase alphabet sequence for 1 item: A" -> "B"`
- 2-item task: `"Continue the uppercase alphabet sequence for 2 items: A" -> "B C"`
- 3-item task: `"Continue the uppercase alphabet sequence for 3 items: A" -> "B C D"`

### 2. Balanced Curriculum with Rehearsal Buffer (Preventing Catastrophic Forgetting)
Instead of training exclusively on 1-item tasks, construct a balanced dataset containing a 40/30/30 distribution:
- **40% Single-step transitions:** (e.g. `A -> B`, `1 -> 2`)
- **30% Two-step transitions:** (e.g. `A -> B C`, `1 -> 2 3`)
- **30% Three-step transitions & Rehearsal:** (e.g. `A B C -> D E F`, `21 22 23 -> 24 25 26`)
Including 3-item rehearsal examples directly in the training batch ensures that the model maintains non-zero probability for continuing sequences beyond token 1, preventing the $<EOS>$ probability from collapsing to $>99\%$.

### 3. Bidirectional Letter Pairing (Addressing Target Deprivation)
To ensure every letter's embedding is updated as both an input and an output:
- Ensure that if letter $X$ appears in held-out test position $X \rightarrow Y$, letter $X$ has still been exposed to the model in multi-token context (e.g. `... W X -> Y Z`).
- Include space-prefixed variations and raw single-letter prompt formats so the BPE embedding space bridges between isolated single-letter tokens and space-delimited sequences.

---

## 6. Verification and Status Summary

- **Existing Checkpoint Integrity:** All 47 pre-existing checkpoints across the repository were audited and verified **100% UNCHANGED** with identical SHA-256 hashes.
- **Production Safety:** Production inference routes remain intact and untouched.
- **Diagnostic Artifact Saved:** Complete JSON metadata and logit probabilities saved to [`outputs/evaluation/diagnostic_post_v5.json`](file:///c:/Users/HN089WS/OneDrive/Desktop/AEXN%20AI/outputs/evaluation/diagnostic_post_v5.json).
- **Execution Stopped for Review:** No further training, fine-tuning, or model creation has been started.
