# Broader technical corpus and larger AXEN pilot

AXEN keeps its existing agent architecture, model implementation, providers and
production checkpoint. This pilot reuses `AXENFoundationModel`, the existing BPE
tokenizer, official PyTorch AdamW, the existing training-step/scheduler helpers,
atomic checkpoint functions, and the supervised training/evaluation service.
It does not install another pretrained model or copy the PyTorch repository.

## Corpus and architecture

`scripts/build_native_corpus.py` fetches 26 documentation files from CPython's
pinned `v3.13.0` tag. Whole documents are assigned to splits before tokenization;
exact long paragraphs are deduplicated with evaluation priority. The corpus has
443,389 training, 22,969 validation and 38,437 test tokens. Source URLs, hashes and
upstream PSF licenses are retained in `training/python_corpus_v1`.

This is a small English technical/Python corpus, not general-world pretraining.
Related concepts occur in different documents; document separation does not prove
semantic independence. Some RST markup remains. The existing Shakespeare BPE is
reused for compatibility and is not optimized for this corpus.

The separate, freshly initialized pilot has **3,482,624 parameters**:
6 layers, embedding dimension 192, 6 attention heads, feed-forward dimension 768,
context length 128, vocabulary 2,048 and dropout 0.1. It does not enlarge or
overwrite the production model in place. Fresh initialization also means it does
not inherit the smaller model's previous training.

The bounded run performs 1,000 next-token pretraining updates, batch size 2,
learning rate 0.0003, warmup/cosine scheduling and gradient clipping. This is only
256,000 token presentations, less than one complete pass over this corpus.
Next-token evaluation samples 4,096 fixed seeded tokens per held-out split.
Reported loss is therefore sampled, not whole-corpus loss.

The next stage uses the existing broader instruction dataset and unchanged
32-case benchmark, with 1,500 AdamW updates, context 128, batch size 2 and gradient
accumulation 2. The existing validation/no-regression/quality gates still apply.
No candidate is automatically deployed. This is one feasibility pilot with no
matched small-model control; its results cannot isolate architecture from data.

## Windows commands

From the AXEN project folder, the command used for this experiment is:

```powershell
# Optional repeat: creates a NEW pretraining run and instruction candidate.
.\.venv\Scripts\python.exe scripts/pretrain_native_pilot.py --pretrain-steps 1000 --sft-steps 1500 --device cpu
```

Inspect the actual pretraining run without starting another:

```powershell
Get-Content .\outputs\training\pretraining\20261015T170031_cbe1c1b5\status.json
Get-Content .\outputs\training\pretraining\20261015T170031_cbe1c1b5\report.json
# Once instruction training starts, this file contains its separate run ID:
Get-Content .\outputs\training\pretraining\20261015T170031_cbe1c1b5\sft_run.json
```

Stop pretraining at a complete optimizer boundary:

```powershell
New-Item -ItemType File .\outputs\training\pretraining\20261015T170031_cbe1c1b5\STOP
```

To resume a stopped pretraining run with the same budgets and inputs:

```powershell
Remove-Item -LiteralPath .\outputs\training\pretraining\20261015T170031_cbe1c1b5\STOP
.\.venv\Scripts\python.exe scripts/pretrain_native_pilot.py --pretrain-steps 1000 --sft-steps 1500 --device cpu --resume 20261015T170031_cbe1c1b5
```

Pretraining checkpoints include weights, model configuration, AdamW state,
scheduler, batch RNG, dropout RNG, step and input provenance. CPU bit-for-bit
stop/resume was tested using a small fixture. CUDA execution of this new pilot
was not tested. Do not resume a completed pilot merely to inspect it: that can
create another instruction experiment. Resume an interrupted instruction stage
with `main.py training resume ITS_RUN_ID` instead.

Windows reported WinError 1455 (insufficient paging-file memory) during an initial
corpus-builder import and the first test collection. After the corpus builder
finished, a sequential rerun passed all three pilot tests in 20.48 seconds.
No system paging-file settings or unrelated processes were changed. CPU is the
tested device for this experiment. A later progress-polling call was rejected by
automatic approval review for possible Microsoft telemetry; it was not retried,
and inspection continued through local status files.

Actual training results belong in the run's `report.json` and the accompanying
`NATIVE_PRETRAINING_RESULTS.md`; lower next-token loss alone is not evidence of
better reasoning or coding.
