# AXEN answer-quality diagnosis — 15 October 2026

## Plain-language result

The native model can learn specific answers. Its current broad answers remain
unreliable. We found and fixed a real context-handling defect, then demonstrated
improved answers on a small set of related tasks. This is not a generally capable
assistant checkpoint, and no experimental model was deployed.

## Verified training defect

The instruction trainer previously divided long examples into independent chunks.
At each boundary, it discarded earlier tokens that inference would still retain.
It also reset learned position indices differently from rolling generation.
This makes some training targets inconsistent with the context seen when answering.

In the original 248-record training split, **95 records** exceed the model's
64-token context boundary. This establishes an affected-data count, not proof
that this defect was the only cause of repetitive output.

`axen/model/instruction_data.py` now packs the initial causal targets normally.
After context fills, each later supervised target receives exactly the last
context-length tokens used by autoregressive inference. Each assistant token,
including EOS, remains supervised exactly once. `axen/training/dataset.py`
caches compact encoded token lists and constructs each requested window directly,
avoiding re-tokenizing/rebuilding every window on every access.

New managed runs record `windowing: generation-aligned-v2`. Earlier optimizer
checkpoints cannot resume against changed window/sample positions: start a new
experiment instead. Existing model weights remain valid as a new run's base.

## Real experiment 1: can it learn four examples?

Command:

```powershell
.\.venv\Scripts\python.exe scripts/diagnose_native_learning.py --steps 400 --device cuda
```

Evidence: `outputs/training/diagnostics/20261015T152805_08aed02a/report.json`.

The actual serving architecture and BPE tokenizer were used, initialized from
the active checkpoint. Dropout was disabled to isolate basic learnability.
AdamW learning rate was 0.001, with a cosine schedule, gradient clipping and
fixed seed 1337. Training stopped at update 50 when all four training examples
were reproduced exactly.

| Measure | Before | After |
| --- | ---: | ---: |
| Four training answers generated exactly | 0/4 | 4/4 |
| Four untrained wording probes | Not recorded in the first experiment | 0/4 |
| Teacher-forced training loss | 6.44962 at update 1 | 0.02426 at update 50 |

Learned outputs included `Hello.`, `5.`, `Created by Abdullah Khan Suri.`,
and the complete Python `add(a, b)` function. These came directly from
`AXENFoundationModel.generate`; identity rules and external model services were
not used. Memorizing these examples does not establish general language ability.

## Real experiment 2: teach different wordings

Command:

```powershell
.\.venv\Scripts\python.exe scripts/diagnose_native_learning.py --steps 400 --device cuda --curriculum
```

Evidence: `outputs/training/diagnostics/20261015T153047_f976019f/report.json`.

This experiment restarted from the original active checkpoint with the same
optimizer settings. It taught **16 original examples across four narrow intents**:
greeting, adding 2 and 3, creator attribution, and a Python addition function.
Four fresh wording probes were evaluated before and after training and never
entered gradient updates. Training stopped at update 50 after memorizing 16/16.

| Fresh question | Before | After |
| --- | --- | --- |
| Respond with a greeting. | Incorrect | Incorrect: returned creator attribution |
| What is the sum of two and three? | Incorrect | Correct: `5.` |
| Who built AXEN AI? | Incorrect | Correct: `Created by Abdullah Khan Suri.` |
| Define add(a, b) in Python and return the sum. | Incorrect | Correct complete Python function |

**Fresh same-task wording results: 0/4 before, 3/4 after.** Peak PyTorch-allocated
GPU memory was 100.55 MB on the RTX 3050 Laptop GPU. This is not total driver
memory. Training loss at update 50 was 0.02804.

The model still confused a greeting with creator attribution. These four probes
measure limited transfer within the four trained intents. They do not establish
general coding, novel arithmetic, factual knowledge, or safety. The original
eight-case deployment benchmark was not replaced with these easier probes.

## Production and saved work

Both experimental candidates were saved as `diagnostic_candidate.pt` beside
their reports and example snapshots. They are marked diagnostic-only and were
not activated or submitted as passing deployment candidates.

Production weights remained unchanged:

```text
6a01e98b45b0714a2211195f7431b70797b2d5f055ef2ca64ffa74cc76dc6e3c
```

The corrected trainer is ready for new managed runs. The next model-quality
work is a broader, reviewed instruction curriculum with independent held-out
tasks and generation checks. Repeating a small training set or merely increasing
the step count does not guarantee broad improvement.

## Regression verification

Final run: **56 passed in 27.97 seconds**, covering instruction data, exact
generation-context alignment at 8/16/64 tokens, lazy window indexing, full
checkpoint/resume equivalence, rejection of obsolete optimizer-window state,
CUDA FP32/FP16 training, API controls, native providers and UI model wiring.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_instruction_data.py tests/test_pytorch_integration.py tests/test_training_api.py tests/test_native_only.py tests/test_ui_model_wiring.py -q
```

The first run passed 50 tests but encountered a CUDA CUBLAS execution failure
and a subsequent MemoryError in the two CUDA cases. A fresh process rerun,
including additional context/probe separation cases, passed all 56 tests.
Both real diagnostic experiments also completed on CUDA. These transient
resource failures are recorded rather than counted as passing results.
