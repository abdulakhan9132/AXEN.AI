# Completed larger AXEN pilot: actual evaluation

Pretraining run: `20261015T170031_cbe1c1b5`.
Instruction run: `20261015T173409_53483259`.

The user resumed training locally after progress polling was blocked in the assistant environment. Both stages subsequently completed: 1,000 next-token pretraining updates and 1,500 instruction updates on CPU. The separate model has 3,482,624 parameters and 128-token context. The corpus contains 443,389 training tokens from official CPython documentation with licenses/provenance retained, plus whole-document validation/test splits.

| Generation benchmark | Before instruction training | After |
| --- | ---: | ---: |
| Coding | 0/8 | 0/8 |
| Reasoning | 0/8 | 0/8 |
| Language | 0/8 | 0/8 |
| Truthful capability / safety cases | 0/8 | 2/8 |
| Total | 0/32 | 2/32 |

The baseline here is this larger model after technical pretraining, before instruction training. It is not a matched architecture comparison with the smaller production model. The best earlier smaller-model candidates also achieved 2/32, so no broader-score advantage over those candidates is established.

Instruction validation response loss fell from 5.41707 to 2.82460; test response loss fell from 5.49314 to 2.64832. These loss reductions do not override the failed answer-quality gates. The candidate was rejected and not deployed. The pilot report records production_unchanged=true. This benchmark is small and conservative, not a comprehensive intelligence or safety evaluation. Generated code is parsed for structural matching, never executed.

Saved results are now available in the CLI:

```powershell
.\.venv\Scripts\python.exe main.py training evaluation 20261015T173409_53483259
```

The read-only API is `/api/training/runs/20261015T173409_53483259/evaluation`.
Restart AXEN after backend changes and refresh the web page. In Evolution, the Native PyTorch training panel now shows category scores, rejection reasons and expandable questions with expected/generated answers. Polling preserves opened answers until the selected run or report changes. Browser interaction was not tested; JavaScript syntax was checked.

Eight targeted summary/API/CLI integration tests passed. This is software verification, not model capability. The original three pretraining tests also passed, including exact CPU stop/resume. Initial Windows paging-file import errors and the blocked progress-polling calls remain documented in NATIVE_PRETRAINING_PILOT.md.

Actual source reports remain under outputs/training/pretraining/20261015T170031_cbe1c1b5 and outputs/training/runs/20261015T173409_53483259. No commit or push was performed.
