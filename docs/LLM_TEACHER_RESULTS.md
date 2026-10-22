# Offline LLM teacher experiment — 2026-10-15

The user authorized training with an LLM. The assisting ChatGPT/Codex LLM
authored 72 short responses and questions, stored literally in
`scripts/train_teacher_lessons.py`. No external API, paid service, model download,
or replacement of AXEN's existing provider/agent architecture was involved.
This is supervised teacher-response imitation, not logit distillation.

Dataset: `training/teacher_lessons_v1` (54 train / 9 validation / 9 test).
Paraphrases of each problem/intent remain together. Arithmetic answers are
checked, Python answers parsed, and ten fixed input/output tests exercise the
five authored Python functions. Other responses have teacher self-review only.
The unchanged 32-case broad benchmark is not included in training. Semantic
overlap with earlier curricula is possible; this is not a general intelligence
or comprehensive safety benchmark.

## Actual execution

- Six targeted software tests passed in 11.03 seconds:
  `tests/test_teacher_lessons.py` and `tests/test_training_sampling.py`.
- Auto/CUDA run `20261015T163748_b0222706` failed with a CUDA out-of-memory
  exception during backpropagation. Its checkpoint remains separate.
- Fresh CPU run `20261015T163838_943db907` completed 1,500 AdamW updates,
  batch size 4, learning rate 0.0003 with warmup/cosine scheduling.
- Initial weights were the earlier candidate
  `outputs/training/runs/20261015T161830_e009bd20/latest.pt`, not production.
- The original approximately 1.33M-parameter AXEN Transformer and tokenizer were
  preserved. There was no model promotion.

| Measurement | Before | After |
| --- | ---: | ---: |
| Broad generated-answer benchmark | 2/32 | 2/32 |
| Validation response loss | 3.86554 | 4.22820 |
| Test response loss | 3.09371 | 3.99838 |

The additional fixed-seed generation audit sampled one question per declared
group: 18/18 taught groups answered correctly, versus 0/3 held-out test groups.
There are no English test groups in this tiny dataset. The seen-question score
measures memorization, not generalization. An alternative paraphrase of a taught
group was not counted as an independent unseen group.

The candidate was **rejected**: held-out loss regressed and the broad quality gates
failed. The production checkpoint hash remained unchanged. These results show
that this small teacher curriculum can teach specific answers but did not improve
measured broader capability. Repeating this experiment alone is not supported as
a remedy for answer quality.

## Windows inspection commands

Run from the AXEN project folder:

```powershell
.\.venv\Scripts\python.exe main.py training status 20261015T163838_943db907
.\.venv\Scripts\python.exe scripts/audit_native_candidate.py 20261015T163838_943db907 --device cpu
```

Detailed evidence is in that run's `run.json`, `report.json`,
`teacher_summary.json`, `seen_unseen_audit.json` and frozen dataset. The reproducible
training command is documented in `training/teacher_lessons_v1/README.md`; it
creates a new candidate, and does not deploy it. No changes were committed or
pushed.
