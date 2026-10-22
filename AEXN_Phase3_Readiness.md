# AEXN GPT — Phase 3 verified modern-English readiness

**PASS for preparation and staging at effective batch 4. No training has started.**

This is a smaller exposure experiment than the previous batch-8 plan. It preserves the native model and optimizer while introducing a new corpus. Lower cross-entropy does not guarantee coherent language.

## Corpus and rights

| Original publisher source | Grant for admitted original text | Documents | BPE tokens |
|---|---|---:|---:|
| Communication in Practice — Jeremy Rose, University of Minnesota Libraries Publishing, 2025 | CC BY 4.0 | 112 | 165,963 |
| Sociology in Everyday Life — Open Oregon; named section authors | CC BY 4.0, individual original-section grants checked | 3 | 4,248 |
| Technical Writing Essentials — Suzan Last and contributors, University of Victoria, 2019 original edition | CC BY 4.0 | 39 | 51,515 |
| **Total** | | **154** | **221,726** |

Original publisher URLs:
- https://open.lib.umn.edu/commpractice/
- https://openoregon.pressbooks.pub/soceveryday1e/
- https://pressbooks.bccampus.ca/technicalwriting/
- License: https://creativecommons.org/licenses/by/4.0/

The publishers' own Pressbooks XML exports were retrieved after inspecting their published license/exception statements. Direct Python downloads fail DNS here; no unverified mirror was substituted. Original exports, source URLs, export SHA-256, post IDs/modification dates, original section HTML/hashes, source grants, attribution and review evidence are retained under `training/modern_english_phase3_20261020_v3`. Content-addressed export hashes provide immutable revision identity where no Git commit is available.

Global CC BY labels do not override exceptions. **152 chapter/revision records were excluded**: {'not_published': 62, 'navigation_or_references': 33, 'borrowed_or_reserved_text_attribution': 36, 'mixed_original_and_restricted_attribution': 16, 'missing_individual_original_grant': 1, 'text_license_exception_or_borrowed_work': 4}. Drafts/trash, sections with borrowed or restricted text, mixed restricted-video activity attributions and the uncleared T. Wells sailboat excerpt were rejected. Media, alt text, captions, quotations, tables, notes and incomplete paragraphs were excluded. OpenStax Psychology was not collected because the current original publisher page requires written permission for LLM ingestion. No noncommercial-only text was admitted, no restricted source was silently substituted, and no artificial examples were created.

The first two untrained drafts are preserved under `modern_english_phase3_20261020_v1` and `..._v2`. They are excluded from final counts and model exposure. The earlier staged draft `outputs/training/runs/modern_english_phase3_20261020_ready` has an explicit STOP and SUPERSEDED record; use the verified v3 run only. Final review removed four additional chapters from the 158-document draft.

## Dataset quality and isolation

- **943 distinct context-256 windows**. Documents were not split into artificially tiny examples to inflate window counts.
- Indexed **19,474 unique historical texts** from training JSONL and frozen run datasets, including protected validation/test text, for leakage filtering only. An additional audit checked **174 unique native texts across six data/training files**, including native validation and test. No test loss/generation was evaluated or used for selection.
- Reused the existing PassageIndex for normalized exact documents and every shared 20-word passage. Near checking follows the freezer's bottom-16 five-word shingle candidate method, with exact Jaccard or containment >=0.85. Both historical and within-batch checks apply.
- No detected duplicate or leakage collision survives admission. Near-duplicate candidate recall is approximate: this does not certify absence of every paraphrase.
- Reused quality_failure and load_reviewed for provenance, evidence hashes, strict UTF-8, controls/replacement characters, unresolved markup, contact-like strings, English/prose density, repeated content and tokenizer checks. Paragraphs are omitted rather than rewritten or completed.
- Existing 4,096-token BPE: **zero unknowns**, exact round-trip, **1.8968 tokens per whitespace-word**, document P95 **2.1510**. No tokenizer or model architecture changes.
- Representative paragraphs were read from each admitted source; all documents receive automated screening. This is not a line-by-line human review or a guarantee of grammatical truthfulness.
- Source balance: communication prose **74.85%**, writing explanations **23.23%**, sociology **1.92%** of BPE tokens. This is concentrated communication/writing prose, not a representative general-English or multi-turn dialogue corpus. More everyday-topic diversity remains desirable.
- Frozen validation and protected test files are byte-identical to Step 3,201. They are copied unchanged into the new run. Their original license evidence is retained.

Final corpus: `training/modern_english_phase3_20261020_v3/reviewed/frozen/`

## Bounded experiment

Microbatch **2**, gradient accumulation **2**, effective batch **4**, context **256**, CUDA FP32. Maximum **200** additional optimizer updates; validate/save every **20**; stop after **five validations without strict overall-CE improvement**, nonfinite loss or STOP. Learning-rate peak **2e-5**, warmup **20**, cosine minimum ratio **0.1**, existing AdamW betas/epsilon/decoupled weight decay and gradient clipping **1.0**.

The full budget consumes **800 distinct windows** with **187,256 supervised next-token targets**, leaving **143** corpus windows unused. No replay is needed. The prior effective-batch-8 budget would still need **657 more windows**; its 1,600-window target is not being claimed met. Batch 4 changes experimental exposure size, not quality thresholds. Cumulative updates can reach **3,401**, or fewer under early stopping.

The existing microbatch-2/context-256 shape previously fit the local 4 GB GPU. This preparation performs forward validation and a native save/restore probe, with **no native backward pass or optimizer update**. Phase-3 backward peak memory has not been remeasured.

## Checkpoint transfer and fresh sampler

Starting checkpoint:
`outputs/training/runs/general_english_phase2_extended_20261020_ready/best_model.pt`

SHA-256:
`24a0488facac022a46fe67e14adc555c6f934bb87a59be14d04c8a7b48b25639`

Exact transfer of all model tensors (**29,549,568 parameters**), all **134 AdamW state entries**, optimizer counters at **3,201**, and CPU/CUDA dropout RNG passed. The old corpus remains at cursor **8,000/22,615** in its original checkpoint; its permutation hash is retained in the new transition record.

This new corpus starts honestly at **epoch 0 / cursor 0**, seed **20261020**, with its own data/window identity and deterministic without-replacement permutation. Old window IDs and cursor are not mapped into the new dataset. Only the learning-rate schedule resets explicitly for this new experiment; internal interruption resumes its saved schedule exactly.

New permutation SHA-256:
`38cdf340f0e88e4213967bf254db486312d3b3615f857f00633843d93c5dfc92`

Synthetic interruption regressions verify model, AdamW, scheduler, RNG, cursor and order equality between uninterrupted and resumed execution. A separate native save/restore probe without an optimizer update passed sampler, scheduler and RNG round-trip. Source weights and checkpoints remain unchanged.

## Validation and generation evaluation

Selection is strict minimum **unchanged overall validation cross-entropy only**, including the starting baseline. Protected test is excluded. Prose and strict-dialogue slices use the same definitions as the completed extended-English run. Research completion or early stopping restores the best validation model/optimizer/scheduler/RNG in memory; latest.pt retains committed progress for exact resume.

Read-only baseline reproduction:
- CE **4.830943172841306**
- Perplexity **125.3291119420726**
- Token accuracy **19.2390919%**
- Supervised validation tokens **107,214**

A separate read-only evaluator is prepared for the same **20 prompts**, independently hashed per-prompt seeds under masters **42, 123, 2026**, temperature **0.75**, top-p **1.0**, maximum **60** new tokens. It emits **60 independently sampled continuations** and **20 greedy continuations separately**. Seeds remain stable under prompt reordering and matched across checkpoints. It writes only stdout and never invokes an optimizer or production activation.

The protocol is ready; no completed three-seed human scoring is being claimed. Each sample has null grammar, coherence and relevance fields until reviewed. Score each dimension 0/1; a full pass requires all three. Review baseline and candidate blind to checkpoint with the same rubric. Proposed success: overall validation CE improvement, prose CE decrease >=0.02, dialogue perplexity regression <=5%, and >=5/20 full human passes in **each** independent sampling seed set. These are experimental thresholds, not guaranteed outcomes or checkpoint-selection substitutes. Lower CE alone does not establish coherent generation.

Interval training diagnostics use five representative prompts; the separate quality protocol retains all 20 prompts and three seed sets.

## Tests, preservation and limits

**33 targeted regressions passed; 2 stale historical snapshot tests deselected.** Coverage includes strict original-vs-restricted attribution, extraction boundaries, duplicate detection, independent seeds and 80 evaluation cases, fresh sampler initialization, invalid cursor rejection, exact optimizer interruption/resume and review tampering.

An initial combined run observed an old batch-2 audit fail because it expects an older trainer hash. Current trainer SHA equals this task's before-state; the old audit was not edited. The other deselected snapshot expects the now-completed extended run to be unstarted. Full repository tests were not run. Details and exact regression command are in regression_results.json.

**All 436 historical checkpoint inventory entries remain unchanged** (size and nanosecond modification time). Historical training JSONL/frozen-dataset hashes, protected model/tokenizer/trainer/evaluator hashes and the source checkpoint SHA were rechecked. The six supplemental native files also hash-identically before/after their audit. All historical checkpoint bytes were not individually rehashed.

Dataset immutability is enforced through frozen content hashes and fail-closed run verification of dataset, review, license evidence, tokenizer, source checkpoint and implementation. This is not an OS read-only ACL. No production module or four-pillar approval gate was changed. `production_eligible=false`, `activated=false`.

## Exact Windows commands

New run:
`outputs/training/runs/modern_english_phase3_20261020_v3_ready`

**Run only after approval:**

```powershell
Set-Location -LiteralPath 'C:\Users\HN089WS\OneDrive\Desktop\AEXN AI'
.\.venv\Scripts\python.exe -B scripts/prepare_modern_english.py execute
```

After an actual interrupted run, use:

```powershell
.\.venv\Scripts\python.exe -B scripts/prepare_modern_english.py execute --resume
```

Separate read-only generation evaluation, stdout only:

```powershell
.\.venv\Scripts\python.exe -B scripts/evaluate_modern_english.py --checkpoint outputs/training/runs/general_english_phase2_extended_20261020_ready/best_model.pt --protocol training/modern_english_phase3_20261020_v3/quality_protocol.json
```

After approved training, repeat with the new run's best_model.pt. Keep greedy/sampling scores separate and complete actual human review before claiming coherence improvement.

Preservation check without training:

```powershell
.\.venv\Scripts\python.exe -B scripts/prepare_modern_english.py verify
```

Preparation and staging are complete. Training awaits approval.
