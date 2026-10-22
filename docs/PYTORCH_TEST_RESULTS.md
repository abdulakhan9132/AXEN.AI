# PyTorch integration verification — 15 October 2026

## Environment

- Windows, Python 3.13.15.
- Installed PyTorch: `2.6.0+cu124`; CUDA build: 12.4.
- Actual detected device: NVIDIA GeForce RTX 3050 Laptop GPU, 4095.5 MB VRAM.
- PyTorch was already installed; the project now declares it in `requirements.txt`.
- AXEN's custom Transformer, BPE tokenizer and agent architecture were retained.

## Automated test results

The expanded regression command covered these files:

```text
tests/test_pytorch_integration.py
tests/test_training_api.py
tests/test_instruction_data.py
tests/test_native_only.py
tests/test_ui_model_wiring.py
tests/test_model_manager.py
tests/test_main_learning_entrypoints.py
tests/test_aexn_gpt_training.py
tests/test_neural_trainer_evolution.py
tests/test_unified_aexn.py
tests/test_application_identity.py
tests/test_autonomous_learning.py
tests/test_public_learning.py
```

| Run/check | Actual result |
| --- | --- |
| Expanded suite | **190 passed, 1 failed** in 116.28 seconds |
| Failing autonomy API test after extending its completion wait | **1 passed** in 25.40 seconds |
| Final training/API suite after the Windows atomic-write fix | **19 passed** in 29.61 seconds |
| New training coverage within the expanded suite | Passed, including CUDA FP32 and FP16; no CUDA skip |
| JavaScript syntax: `node --check app/ui/static/js/training.js` | Exit 0 |
| Python compile checks for new training/hardware modules and verification script | Exit 0 |
| `git diff --check` on changed tracked integration files | Exit 0; Git emitted existing Windows line-ending notices |

The original **191 selected test cases** passed across the suite and targeted
rerun. The final focused run also passed a newly added atomic-write regression,
for **192 distinct selected cases verified** across these runs. The full suite
was not rerun after the test timing change and the final training-file I/O fix;
the affected training/API tests were rerun. This is not a claim that every test
in the repository was executed.

The API test failure was `finish(worker)` exceeding a five-second wait while
starting the existing offline learning process. Its purpose is operator controls
and event-cursor correctness, not process-start latency. It now allows 20 seconds
in that test. The other tests retain their existing default completion waits.

Two existing API tests also needed the repository's `InProcessLoop` test backend
because this execution environment denies the socket machinery used by the
default Windows asyncio loop. An old native-model display-name assertion was
updated to match the existing catalog's `AEXN GPT 1.0` label. Production model
names/routing were not changed for that assertion.

Earlier development runs found and corrected a Windows byte-lock read conflict,
a test assumption that included FastAPI routers are flattened, and a numerical
accumulation comparison sensitive to Adam's treatment of near-zero key-bias
gradients. The accumulation comparison now uses a larger test-only epsilon;
production AdamW still defaults to `eps=1e-8`.

## What the tests establish

- Transformer forward shapes and independence from future input tokens.
- Cross-entropy calculation, finite Autograd gradients and actual AdamW updates.
- Synthetic held-out loss reduction and token-weighted partial accumulation.
- Bit-for-bit CPU checkpoint/resume equivalence to uninterrupted training,
  including dropout RNG, Adam moments, scheduler and sample order.
- CPU fallback when CUDA detection is unavailable.
- Actual CUDA FP32 and FP16 training, GradScaler state and GPU allocator metrics.
- Dataset/benchmark provenance checks and refusal to resume altered datasets.
- Separate held-out generation scores for coding, reasoning, language and safety.
- Refusal to approve a lower-loss candidate that fails generation/safety gates.
- Explicit approval and rollback mechanics using a deliberately passing test
  report fixture. This fixture is not evidence of a production-quality model.
- Start/stop/resume API routing, operator headers/origin checks, CLI dispatch,
  verified-experience import, native provider compatibility, identity, agent/tool
  behavior and existing autonomy/public-research regressions.

## Real training experiment

Run `20261015T145705_c642d636` used the actual active native BPE checkpoint and
the original 248/31/31 train/validation/test records. It launched a hidden worker,
stopped during startup, saved state at update zero, resumed in another worker,
and completed **8 CUDA FP16 optimizer updates**. The original checkpoint was
unchanged.

| Measurement | Baseline | Candidate |
| --- | ---: | ---: |
| Validation assistant-token loss | 7.50043 | 7.04208 |
| Test assistant-token loss | 7.34120 | 6.91974 |
| Held-out generation cases passed | 0/8 | 0/8 |

Peak PyTorch-allocated GPU memory was **41.98 MB**; reserved memory was 48 MB.
These are allocator metrics, not total NVIDIA driver/context consumption.
The candidate's state was **rejected**, with all four generation-category gates
failing. No model was deployed. Lower loss did not establish better reasoning,
coding competence or general intelligence.

Production checkpoint SHA-256 before and after:

```text
6a01e98b45b0714a2211195f7431b70797b2d5f055ef2ca64ffa74cc76dc6e3c
```

The original experiment's full evidence is under
`outputs/training/runs/20261015T145705_c642d636/`: `verification.json`,
`report.json`, `metrics.jsonl`, input snapshots and `latest.pt`.

A later verification attempt made while the larger test process was active
failed during initialization with PyTorch `bad allocation`. It produced no
candidate checkpoint and did not alter production. Avoid running unrelated
memory-heavy test/training processes concurrently on the 8 GB machine.

Another worker attempt preserved a step-five checkpoint but exited after Windows
returned `WinError 5` when a status reader temporarily prevented file replacement.
Atomic writes now retain the previous file and retry transient `PermissionError`
for up to two seconds. The new regression checks this behavior; all 19 affected
training/API tests passed after the fix. Previous experiment records were kept.

The final **post-fix** real verification succeeded:
`20261015T151310_3dedac45`. It started a hidden worker, stopped at update zero,
restored the full checkpoint in a second worker, completed all eight CUDA FP16
updates and evaluated both held-out splits and all eight generation cases.
Peak allocated GPU memory was again **41.98 MB**. The candidate was correctly
**rejected**; production's SHA-256 remained unchanged. Full final evidence is in
`outputs/training/runs/20261015T151310_3dedac45/verification.json`.

## Limits

The web panel's API behavior and JavaScript syntax were verified. An interactive
browser session was not tested in this environment. BF16 is guarded by device
support but was not exercised; FP32 and FP16 were exercised on CUDA. No real
production candidate was approved, deployed or rolled back. Deployment/rollback
were tested with isolated fixtures. The included benchmark is eight smoke cases,
not a comprehensive coding or safety benchmark.

See [Windows setup and training commands](PYTORCH_TRAINING.md).
