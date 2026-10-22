# Extended Phase 2 English continuation — preparation only

**Readiness: PASS for the verified 7.75% dialogue continuation. Training is not started. Production activation remains disabled.**

Starting checkpoint: `outputs/training/runs/general_english_phase2_balanced_v2_ready/best_model.pt`.
New run: `outputs/training/runs/general_english_phase2_extended_20261020_ready`.

## Measured sampling, not an assumed carry-over

The source checkpoint was independently reconstructed from the seed-42 original shuffle followed by its recorded 1,600-window balancing operation. Its consumed prefix and entire 22,615-window permutation match the checkpoint hash.

For this continuation, a genuine dialogue window conservatively means an existing reviewed `everyday` source window containing at least two distinct visible line-start speaking roles, each followed by text, in the actual context-256 input. This is structural evidence from the original documents, not a claim of semantic quality. Windows with only one visible role, dialogue fragments without role markers, or everyday prose are not counted as genuine two-speaker windows.

| Sampling segment | Windows | `everyday` label | Genuine two-speaker dialogue | Genuine share |
|---|---:|---:|---:|---:|
| Original source order `[3200:8000]` | 4,800 | 54 | 37 | 0.770833% |
| Prepared order `[3200:8000]` | 4,800 | 372 | 372 | 7.75% |

The original segment has 39 windows with at least one visible speaking role; 37 contain two. The label alone therefore overcounts dialogue. The previous 8% balancing does not continue into this segment.

Only **372 qualifying genuine windows remain unvisited** across the entire source tail. Exactly 8% of 4,800 would require 384. Staging 384 would require replay or counting nonqualifying windows. The prepared plan uses the nearest feasible maximum, **372 genuine dialogue + 4,428 prose windows**, without replacement. It consumes all currently unvisited qualifying two-speaker windows; future continuations would have none left under this conservative definition. Other partial dialogue-source windows remain in the tail and are not deleted.

The existing balanced-continuation helper is reused with strict dialogue verification, a local seed-42 generator, and no category-only fallback in strict mode. The first 3,200 consumed IDs retain their exact order. All scheduled IDs are fresh. All 22,615 IDs remain present exactly once; unselected IDs retain their original relative order in the tail. Reordering delays some original segment IDs but drops none. The maximum ending cursor is 8,000, leaving 14,615 unvisited windows in epoch zero. No epoch restart is permitted.

Prepared categories are factual 1,944; educational 1,124; explanations 1,203; essays 157; genuine everyday dialogue 372. Across each 20-update/160-window validation block, genuine counts range from **5 to 19** (3.125–11.875%); 7.75% is the full-run share, not a per-block guarantee. Exact scheduled IDs and every block count are in `sampling_audit.json`.

## Checkpoint and sampler integrity

- Source checkpoint SHA-256: `683950cf87b46be498159e04011f0145e89660cafa24d5752b003669c023b1af`.
- Source permutation identity: `19b414e2d7feeedc8ae27d0d054f3cd98002cdd38bf01944df196dc263919560`.
- Prepared permutation identity: `e0a594919d8584d395568e20451a50c443eb469b3dc58af19ba6ea448d4502c7`.
- Prepared order-file SHA-256: `3a6e78318c17224d37f757ef4cd4cd1f1351418a370f300af5743619da069348`.
- Window identity: `ce3e512ef23a9407f2c8778ac6dbfd3a2b297023c5af92cfd070a77d934581c7`.
- The source run-spec hash, checkpoint/config compatibility, finite weights, all 134 AdamW parameter states and 268 finite moment tensors were checked. Every AdamW step counter is 2,601.
- The native 29,549,568-parameter Transformer and unchanged 4,096-token BPE load exactly. Every loaded weight and AdamW moment matches the checkpoint bit-for-bit. CPU and CUDA RNG states match the source.
- Native save/restore at cursor 3,200 and local step zero was exercised in separate verification directories, including scheduler and CPU/CUDA RNG equality. No native optimizer update occurred. Synthetic dropout regressions separately exercise interruption after actual tiny optimizer updates and prove bit-for-bit uninterrupted/resumed equality.
- Source dataset files and staged frozen split hashes are identical. License evidence, benchmark and quality-review identities remain checked by the existing execution path. The protected test split is copied and hashed for preservation, but never evaluated for this preparation or used for selection.
- All 412 historical checkpoint size/mtime inventory entries and the recorded source-run non-checkpoint file hashes remain unchanged. The selected source checkpoint is also SHA-256 checked. Native model, tokenizer and production evaluator implementation hashes remain unchanged.

The new opt-in `checkpoint_order` continuation policy fixes the old assumption that a checkpoint must still carry the original shuffle. It verifies the actual source permutation hash, a hash-bound explicit prepared order, unchanged consumed prefix and complete bijection. Every saved/restored cursor must equal the starting cursor plus committed optimizer-update coverage, capped at the epoch end. Tampering cannot silently skip windows or restart from zero.

## Bounded configuration

| Item | Configuration |
|---|---|
| Maximum additional optimizer updates | 600 |
| Cumulative update ceiling | **2,601 + 600 = 3,201** |
| Effective batch | 8 windows: microbatch 2 × accumulation 4 |
| Context / precision / device | 256 / FP32 with TF32 disabled / CUDA |
| Optimizer | Existing AdamW; all moments and step counters retained |
| LR schedule | New bounded warmup/cosine schedule: peak 2e-5, warmup 20, floor 2e-6 |
| Validation and checkpoint intervals | Every 20 updates |
| Early stopping | Five successive validation checks without strict overall validation-CE improvement |
| Selection | Minimum overall validation cross-entropy only; starting baseline included |
| Production | `production_eligible=false`, `activated=false` |

The completed source schedule has `last_epoch=200` and terminal LR 2e-6. It is intentionally reset for the separate 600-update experiment; AdamW moments are preserved. Interruptions **within this run** restore the saved scheduler exactly. Early stopping can end before 600 updates, and the selected best checkpoint can correspond to fewer updates than the latest checkpoint. No perplexity or language-quality improvement is assumed.

On normal completion or validation early stopping, the research trainer restores the best checkpoint's weights, optimizer, scheduler, sampler position and RNG into memory. `best_model.pt` remains the validation-selected research result. `latest.pt` retains the last committed progress and is not overwritten by rollback; `--resume` restores that latest state. `rollback.json` explicitly records both last and selected cursors/steps. A manual/resource pause remains resumable and is not mistaken for validation early stopping. Rollback never activates the assistant.

## Evaluation correction and metrics

The original evaluation reset each prompt to seed 42. That remains available as `legacy_fixed_seed` for historical comparisons. The opt-in extended harness adds:

1. **Greedy**, temperature zero, reported separately from all sampling.
2. **Legacy controlled sampling**, temperature 0.75, top-p 1.0, 60 new tokens, seed 42 for every prompt, unchanged.
3. **Independently seeded controlled sampling**, identical decoding settings, with a stable per-prompt SHA-256-derived seed. Prompt reordering does not change a prompt's seed.

All 20 fixed prompts are retained. Mode, settings and actual seed are recorded with each full continuation. Mode-specific repetition, diversity, newline and dialogue-label summaries remain separate. Evaluation sampling preserves training CPU/CUDA RNG. Two native legacy examples were compared with the historical source report and reproduced their token sequences exactly; the native examples and independent/greedy counterparts are in the preparation evidence directory. This seed fix does not itself establish improved language quality or semantic prompt relevance.

The interval hook previously wrote monitoring before prose/dialogue metrics existed. It now logs after those slices are computed. For this run, the strict dialogue slice uses qualifying two-speaker validation windows; non-`everyday` source windows form the prose slice. The remaining five partial/unverified everyday windows contribute to overall validation but are not mislabeled as prose or genuine dialogue. Slice window counts are always recorded. Old row-based slice results therefore should not be compared blindly with these newly defined strict slices.

Read-only validation of the starting weights, without evaluating test:

| Validation view | Windows | Cross-entropy | Perplexity | Token accuracy |
|---|---:|---:|---:|---:|
| Overall | 464 | 4.8844353 | 132.2158 | 19.0675% |
| Prose | 348 | 5.2675720 | 193.9445 | 13.5969% |
| Genuine dialogue | 111 | 3.5079882 | 33.3810 | 38.7376% |

Overall loss exactly reproduces the source checkpoint's reported validation loss. Monitoring retains slice CE/perplexity/accuracy, last-update train/validation gap with its noisy-loss limitation, prompt-distribution diagnostics, uppercase novelty, repeated tokens/bigrams/newlines, dialogue-label intrusion and full generated continuations. Readability and prompt relevance still require qualitative review; lexical overlap is only a proxy.

## Verification and execution

Final regression results and a hash-bound readiness record are in `outputs/training/extended_english_preparation_20261020/`. Tests cover deterministic strict balancing, genuine-window classification, fail-closed detection, seed independence and legacy compatibility, RNG preservation, interval slice logging, exact model/AdamW/dropout/scheduler/cursor resume, skipped-cursor and order-tampering rejection, baseline-best rollback on both normal completion and early stopping, checkpoint preservation and canonical training-lock behavior. Synthetic fixtures never touch historical checkpoints. The two unrelated legacy supervised-runner execution tests are excluded.

The staged run contains no `latest.pt`, `best_model.pt`, training metrics or training status. Canonical execution still acquires `outputs/training/trainer.lock`, verifies inputs and refuses accidental fresh execution over an existing run. Existing four-pillar production approval logic is preserved.

**Execute only after the user's next explicit approval:**

```powershell
Set-Location -LiteralPath 'C:\Users\HN089WS\OneDrive\Desktop\AEXN AI'
.\.venv\Scripts\python.exe scripts/prepare_general_english.py execute --run-dir outputs/training/runs/general_english_phase2_extended_20261020_ready
```

After an interruption of an approved run, append `--resume` to that command. Do not use the old staging script, which contains a directory-cleaning branch; this preparation uses the new fail-if-present staging script and preserves the old run.

No training command has been executed. Readiness is technical preparation readiness, not production acceptance or a forecast of model quality. The full 600-update CUDA trajectory remains unexecuted.
