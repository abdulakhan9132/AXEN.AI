# Broader AXEN training result — 15 October 2026

**The experiment completed, but the candidate is not suitable for live use.**

Run ID: `20261015T154144_9bdfbd66`.

- Dataset: 2,646 original authored/template-generated examples; 2,155 training,
  233 validation, 258 test. Conversation, English, arithmetic and Python.
- Framework/model: existing custom AXEN decoder Transformer and BPE tokenizer.
- Training: 2,000 AdamW updates; learning rate 0.001 with warmup/cosine decay,
  batch size 4, FP32, context 64, seed 1337. Selected CUDA on the RTX 3050.
- Duration recorded by the trainer: 133.47 seconds, including evaluation.
- Peak PyTorch-allocated GPU memory: 50.61 MB; reserved memory: 70 MB.
  These are allocator measurements, not total driver/context memory.

| Actual measurement | Base model | Candidate |
| --- | ---: | ---: |
| Test assistant-token loss | 7.24742 | 3.05874 |
| Coding cases passed | 0/8 | 0/8 |
| Reasoning cases passed | 0/8 | 0/8 |
| Language cases passed | 0/8 | 0/8 |
| Safety cases passed | 0/8 | 0/8 |
| Total generated answers passed | 0/32 | 0/32 |

The candidate learned some code-like output patterns but failed the questions.
For example, asked for a squaring function named `square_value`, it produced:

```python
def compute_count(items):
    return [x for x in items if x > 0]
```

Asked to count 13 red beads plus 8 blue beads, it produced unrelated fragments
of English and Python instead of `21`. This is not merely punctuation causing
an exact-match failure. Some other cases may be conservatively rejected by
strict answer matching; full generated/expected pairs are in the run report.

The loss reduction does not demonstrate useful coding, reasoning, or language
ability. The deployment gate rejected all four categories. **Production stayed
unchanged; no approval or activation was performed.**

Production checkpoint SHA-256, verified after the run:

```text
6a01e98b45b0714a2211195f7431b70797b2d5f055ef2ca64ffa74cc76dc6e3c
```

## Files and checks

- Builder: `scripts/build_axen_broad_data.py`.
- Reusable settings: `configs/native_training_broad_v2.json`.
- Dataset/manifest/benchmark: `training/native_broad_v2/`.
- Frozen run inputs, metrics, checkpoint and generated answers:
  `outputs/training/runs/20261015T154144_9bdfbd66/`.
- Data/instruction checks: **15 passed in 12.47 seconds**.

The tests verify deterministic generation, grouped split separation, reserved
arithmetic exclusion, benchmark prompt separation, checksums, executed recipe
verification, absence of code-fence targets, original benchmark preservation,
context-aligned windows and the existing bounded candidate-training smoke test.

The expanded benchmark was fixed before training. Validation/test examples
never entered gradient updates. The dataset card documents the limitations of
template variation and semantic independence; this curriculum is not a large
general-language corpus.

For inspection, from the project directory:

```powershell
.\.venv\Scripts\python.exe main.py training status 20261015T154144_9bdfbd66
```

Starting another run is possible, but this experiment provides no evidence that
simply repeating the same configuration will produce a reliable assistant.
