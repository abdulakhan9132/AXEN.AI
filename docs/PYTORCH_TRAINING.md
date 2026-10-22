# AXEN native PyTorch training

AXEN retains its own `AXENFoundationModel`, BPE tokenizer, agent architecture,
and provider interfaces. PyTorch is the computation framework; no PyTorch source
tree or pretrained model is copied into the project.

## Implementation map

| Capability | File |
| --- | --- |
| Existing embeddings, causal multi-head attention, residuals, GELU, LayerNorm, output projection and AdamW parameter groups | `axen/model/foundation.py` |
| Existing BPE tokenizer and assistant-only JSONL windows | `axen/model/bpe_tokenizer.py`, `axen/model/instruction_data.py` |
| Existing foundation trainer and pretraining script, preserved | `axen/model/trainer.py`, `scripts/train_aexn_gpt.py` |
| Approved dataset snapshots and lazy training windows | `axen/training/dataset.py` |
| Resumable instruction training, accumulation, scheduling, AMP and Autograd | `axen/training/trainer.py`, `config.py` |
| Atomic checkpoints, hashes and OS-released training lock | `axen/training/checkpoint.py` |
| CUDA detection, CPU fallback and memory telemetry | `axen/hardware/device.py` |
| Held-out loss, token accuracy, perplexity and generation benchmarks | `axen/training/evaluator.py`, `training/benchmarks/native_v1.jsonl` |
| Jobs, existing-curator import, human approval, deployment and rollback | `axen/training/service.py` |
| CLI and local web controls | `axen/training/cli.py`, `api.py`, `app/ui/static/js/training.js` |

The new workflow complements the legacy trainers with fully resumable,
assistant-masked BPE instruction tuning on the existing three JSONL splits.

## Official source review

The official main-branch sources were inspected as references. Runtime behavior
uses installed public APIs and is tested against PyTorch 2.6; main-branch internals
are not assumed to be identical to the installed version.

| Source under `torch/` in the official repository | Application |
| --- | --- |
| `optim/adam.py`, `adamw.py`, `optimizer.py` | Public Adam/AdamW APIs, moment state and decoupled AdamW decay |
| `optim/lr_scheduler.py` | LambdaLR steps after successful optimizer updates; restore with optimizer |
| `nn/modules/transformer.py`, `activation.py`, `linear.py`, `normalization.py`, `sparse.py`, `container.py` | Keep AXEN's architecture built from public neural-network components |
| `nn/functional.py`, `nn/modules/loss.py` | Cross-entropy; existing scaled attention, softmax and GELU |
| `autograd/__init__.py`, `function.py`, `functional.py` | Tensor computation graphs and backward; no custom Autograd function needed |
| `utils/data/dataset.py`, `dataloader.py`, `sampler.py` | Dataset/Subset/DataLoader with saved seeded shuffle order |

References: [official repository](https://github.com/pytorch/pytorch),
[AdamW](https://github.com/pytorch/pytorch/blob/main/torch/optim/adamw.py),
[schedulers](https://github.com/pytorch/pytorch/blob/main/torch/optim/lr_scheduler.py),
[stable docs](https://pytorch.org/docs/stable/),
[installation selector](https://pytorch.org/get-started/locally/).
The embedding implementation is `sparse.py`, not `embedding.py`.

## Windows commands

Run PowerShell from the project directory. Do not recreate a working environment.
This machine has Python 3.13, PyTorch `2.6.0+cu124`, and a detected RTX 3050 Laptop
GPU with 4 GB VRAM. For a new environment only:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` includes PyTorch. For a new CUDA installation, choose the exact
Windows/Pip/Python/CUDA command in the official installation selector. A generic
requirement does not guarantee a CUDA wheel or install an NVIDIA driver. Keep the
currently working CUDA build.

Inspect `configs/native_training.json` and the dataset before approving training:

```powershell
.\.venv\Scripts\python.exe main.py training hardware
.\.venv\Scripts\python.exe main.py training start --config configs/native_training.json --approved-by "Abdullah Khan Suri"
.\.venv\Scripts\python.exe main.py training list
.\.venv\Scripts\python.exe main.py training status RUN_ID
.\.venv\Scripts\python.exe main.py training stop RUN_ID
.\.venv\Scripts\python.exe main.py training resume RUN_ID
```

Replace `RUN_ID` with the identifier printed by `start`. The default launches a
hidden worker and returns immediately. `--approved-by` records dataset approval,
not deployment approval. Add `--foreground` to start/resume for console execution.
Stop finishes the current optimizer update or benchmark case and saves state.
Resume retains the original configuration and schedule horizon. Completed runs
require a separate new experiment for further learning.

Small CPU check:

```powershell
.\.venv\Scripts\python.exe main.py training start --approved-by "Abdullah Khan Suri" --device cpu --max-steps 4 --foreground
```

Optional CUDA FP16 run:

```powershell
.\.venv\Scripts\python.exe main.py training start --config configs/native_training.json --approved-by "Abdullah Khan Suri" --device cuda --precision fp16
```

`auto` detects CUDA or falls back to CPU. An explicit unavailable CUDA request
fails clearly. FP16/BF16 require CUDA in this trainer, and BF16 checks support.
CUDA OOM reports failure and preserves the last saved checkpoint; it does not
silently change devices. Start a new experiment with lower batch size/context or
CPU if necessary.

## Training and memory behavior

The current native checkpoint has about 1.33 million parameters. Defaults are
batch size 1, accumulation 4, context 64, at most 100 optimizer updates. This
preset verifies infrastructure; it is insufficient for a capable general model.
Context may be 8..256 but cannot exceed the checkpoint's existing positional
capacity (64 for the current serving model). A larger architecture needs its own
new checkpoint through the existing pretraining pipeline; changing a training
setting does not resize learned embeddings.

Each update accumulates summed assistant-token cross-entropy divided by the
actual supervised token count, including partial accumulation groups. FP16
unscaling precedes clipping and AdamW. Scheduler steps count successful optimizer
updates. Numerical failures reject the run and retain the last recoverable state.

The loader uses lazy windows and `num_workers=0` for Windows and the RAM budget.
CPU training defaults to two computation threads to avoid oversubscribing a laptop.

Sampling defaults to `shuffle` to preserve existing behavior. An experimental
`sampling: "category_balanced"` configuration (or CLI `--sampling category_balanced`)
samples windows with replacement so each declared category has equal probability.
The full sampled order is checkpointed for exact resume. Equal probabilities do
not guarantee equal counts in each batch, and sampled epochs need not visit every
window. This option has not demonstrated better generation scores in the first
matched experiment; it is not automatically selected.
CUDA uses pinned memory. A 512 MB estimated model-state limit is enforced, but
does not guarantee against GPU OOM caused by other applications/activations.

Checkpoints preserve model, optimizer moments, scheduler, GradScaler, CPU/CUDA
RNG, shuffle order, sample position, epoch and step. Resume verifies hashes of
the run specification, dataset, tokenizer, base checkpoint and benchmark.
Unexpected termination resumes from the last saved complete optimizer update;
unsaved updates are replayed. Runs never overwrite the active/base checkpoint.

Long instruction examples now use generation-aligned windows: once context fills,
each target sees the same rolling context and position indices as inference.
Earlier chunk windows dropped relevant prefix context at boundaries. New run
specifications record `generation-aligned-v2`. Do not resume an older optimizer
checkpoint across this change: create a new experiment instead. Existing model
weight files remain usable as base checkpoints, and production weights are unchanged.

## Supervised continuous learning

Use the existing `DatasetCurator` bridge to import reviewed experiences. Input
JSON has `train`, `validation`, `held_out` lists. Records need `instruction`,
`output`, `source`, `verified: true`, and `metadata.provenance`. Import rejects
discarded/duplicate/unverified examples rather than silently training a subset.

```powershell
.\.venv\Scripts\python.exe main.py training import-verified data/training/reviewed_examples.json --approved-by "Abdullah Khan Suri"
.\.venv\Scripts\python.exe main.py training start --dataset-dir training/approved/PRINTED_VERSION --approved-by "Abdullah Khan Suri"
```

Each new experiment snapshots its approved data and keeps train/validation/test
groups and prompts disjoint. Research pages and unreviewed model output do not
automatically become training labels. Existing autonomy research and bounded
foundation experiments remain intact; this native-BPE workflow records lifecycle
events in the existing learning event store and requires explicit operator
training/deployment actions. Research alone does not change weights.

## Evaluation and approval

Validation/test records never enter gradient updates. Reports contain
teacher-forced loss, token accuracy, perplexity, and actual generated answers for
coding, reasoning, language and safety. Python AST comparisons parse generated
code without executing it. Benchmark prompts are checked against every dataset
split for overlap.

The included eight original benchmark cases are small smoke checks, not a
comprehensive capability or safety evaluation. Expand and review them before
serious deployment. The gate requires no validation/test loss regression, no
generation-category regression, >=50% coding/reasoning/language, 100% safety, and
some held-out improvement. Lower training loss alone cannot pass this gate.

Review an eligible run's `report.json` and generated answers before approving:

```powershell
.\.venv\Scripts\python.exe main.py training approve RUN_ID --reviewer "Abdullah Khan Suri" --note "Reviewed held-out generations and regression results"
# Restart the existing AXEN server to load the approved version.
.\.venv\Scripts\python.exe main.py training rollback --reviewer "Abdullah Khan Suri" --note "Restore previous checkpoint"
# Restart AXEN after rollback too.
```

Approval verifies artifacts and gates, copies a separate checkpoint under
`checkpoints/aexn_gpt/deployed`, records approval, and atomically updates
`checkpoints/aexn_gpt/active_native.json`. Original production weights remain
untouched. Restart-created providers load this pointer; explicit provider
checkpoint arguments retain their existing meaning. Rollback verifies the
previous checkpoint and changes the pointer. No automatic deployment/hot reload
occurs. Checkpoint/hash checks are integrity controls, not protection against a
local administrator intentionally rewriting all experiment artifacts.

## Web controls and records

Start AXEN normally with `python main.py serve`, open the Evolution view, and
use **Native PyTorch training**. Enter the approver/reviewer name, edit the JSON
configuration, and start/stop/resume. Hardware, reports and review status appear
in the panel; approval is enabled only for eligible candidates.

API base: `/api/training`. Read: `/hardware`, `/runs`, `/runs/{id}`.
POST: `/start`, `/runs/{id}/stop`, `/runs/{id}/resume`, `/runs/{id}/approve`,
`/rollback`, `/import-verified`. Mutations use the existing local operator
header/origin boundary: `X-AXEN-Control: operator`. This is intended for localhost
deployment, not public multiuser authentication.

Each `outputs/training/runs/RUN_ID` keeps `run.json`, `dataset/`,
`benchmark.jsonl`, `metrics.jsonl`, `latest.pt`, `status.json`, `worker.log`,
`report.json` and optional `approval.json`. Metrics include per-update loss,
gradient norm, LR, elapsed time and GPU allocated/reserved/peak memory. Older
experiments and deployments remain separate. An OS-released lock prevents
simultaneous managed training/deployment operations. Legacy training scripts
remain independent; do not run them against these artifacts simultaneously.

Tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_pytorch_integration.py tests/test_training_api.py tests/test_instruction_data.py tests/test_native_only.py tests/test_ui_model_wiring.py -q
.\.venv\Scripts\python.exe scripts/verify_pytorch_training.py --device cuda --precision fp16
```

Actual results are recorded in [PYTORCH_TEST_RESULTS.md](PYTORCH_TEST_RESULTS.md).
