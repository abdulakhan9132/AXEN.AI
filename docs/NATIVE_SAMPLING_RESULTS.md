# AXEN seen/unseen and sampling diagnosis — 15 October 2026

The previous candidate could not reliably answer even its own training questions.
Changing the sampling distribution did not resolve the problem in the bounded
comparison below. No candidate was deployed and no default was changed.

## Audit of the 2,000-update broad candidate

Run: `20261015T154144_9bdfbd66`.

The audit selected a fixed-seed sample of up to eight distinct declared groups
per category. It generated answers directly from the candidate weights, using
the actual tokenizer and prompt format; no answer rules or external models were
used. Training questions were scored as a memorization diagnostic, not a held-out
capability measure.

| Category | Sampled training answers correct | Sampled unseen answers correct |
| --- | ---: | ---: |
| Coding | 0/8 | 0/4 |
| Conversation | 0/8 | 0/6 |
| English | 0/8 | 0/8 |
| Arithmetic/reasoning | 1/8 | 0/8 |
| Total | **1/32** | **0/26** |

The test split has only four coding recipe groups and six conversation groups;
the audit does not duplicate groups to inflate sample counts.

Window counts revealed imbalance after long-answer expansion:

| Category | Records | Training windows |
| --- | ---: | ---: |
| Coding | 448 | 4,624 |
| Conversation | 432 | 432 |
| English | 483 | 483 |
| Arithmetic/reasoning | 792 | 792 |
| Total | 2,155 | 6,331 |

Coding supplied about **73% of sampled windows** under uniform window shuffling.
This is an exposure imbalance, not proof it caused every failure. The low score
on seen questions indicates poor fit/exposure robustness in addition to failure
on unseen questions; it does not establish that model size alone is the cause.

## Matched sampling comparison

Two new experiments started from the same broad candidate checkpoint. Both used
the same frozen dataset/benchmark, seed, batch size 4, context 64, CUDA FP32,
AdamW learning rate 0.0003, warmup/cosine schedule and **500 additional updates**.
Only the sampling policy differed.

| Policy | Run ID | Generation checks passed | Decision |
| --- | --- | ---: | --- |
| Existing shuffled windows | `20261015T161756_2a327bcb` | **2/32** | Rejected |
| Equal category sampling probability | `20261015T161830_e009bd20` | **2/32** | Rejected |

Both scored 0/8 coding, 0/8 reasoning, 1/8 language and 1/8 safety. The comparison
does not demonstrate a balanced-sampling advantage. Additional training improved
the aggregate benchmark count from the earlier 0/32, but 2/32 remains inadequate.
These are repeatedly inspected diagnostic checks, not a fresh confirmation set.

`category_balanced` remains an optional experimental setting; `shuffle` remains
the default. Replacement sampling gives equal expected category probabilities,
not guaranteed per-batch balance or complete per-epoch coverage. The selected
order is persisted so interrupted training resumes exactly.

Production's checkpoint hash was checked before/after; it remained unchanged.
The checkpoints are experimental and failed deployment gates. A score improvement
of two cases is not evidence of a reliable general assistant.

## Reproduce and inspect

```powershell
.\.venv\Scripts\python.exe scripts/audit_native_candidate.py 20261015T154144_9bdfbd66 --device cuda
.\.venv\Scripts\python.exe scripts/compare_native_sampling.py 20261015T154144_9bdfbd66 --steps 500
```

Commands above create/recompute diagnostics; the second trains two new separate
candidates. Saved evidence for the completed runs:

- `outputs/training/runs/20261015T154144_9bdfbd66/seen_unseen_audit.json`
- `outputs/training/runs/20261015T154144_9bdfbd66/sampling_comparison_500.json`
- Each arm's `run.json`, `report.json`, `metrics.jsonl`, `status.json`, `latest.pt`.

New tooling is in `scripts/audit_native_candidate.py` and
`scripts/compare_native_sampling.py`; optional sampling is implemented in the
existing `axen/training/dataset.py`, `config.py`, `trainer.py`, and `cli.py`.

Verification: **24 tests passed in 22.17 seconds**, covering category exposure,
deterministic sampling, exact saved-order/dropout/Adam resume under both policies,
existing CPU/CUDA FP32/FP16 training and local API controls. Actual matched CUDA
runs then completed successfully. Neither the deployment thresholds nor expected
answers were relaxed.
