# AEXN native model: initial audit and approval plan

Date: 19 October 2026. Scope: Phase 0 inspection, Phase 1 **existing** corpus assessment, and Phase 2 tokenizer/architecture diagnostics from the supplied master prompt. This report does not authorize training or implementation of the later phases.

## Decision

Keep GPT 1.0 routing and all checkpoints unchanged. Retain the 29.55M GPT 2.0 architecture for the next proposed experiment. Repair training safeguards and data isolation before collecting or training on a larger corpus. The available evidence does not establish an improved native assistant.

No training updates, dataset downloads, package installs, promotion, server restart, Git staging, commits, resets, or pushes were performed during this audit. A small CPU model was instantiated for forward-only causal diagnostics. Existing tests also instantiate optimizers and save temporary toy checkpoints; tests that execute training updates were excluded.

Evidence is in `outputs/native_initial_audit_20261019/`: `diagnose.py`, `evidence.json`, `raw_inference.json`, three test XML files, and `verification.json`. These are audit artifacts, not a second trainer or evaluator. The paths in this document are relative to the existing project root.

## Phase 0: repository findings

### Architecture and active routing

The FastAPI application and existing JavaScript UI remain the single assistant interface. `app/ui/static/js/app.js:774` sends chat messages to `/api/v2/chat`; `app/ui/app.py:283` dispatches through `AxenBackendService.unified_response`. Ordinary chat passes through `AssistantController`, its `AgentLoop`, `ProviderChatAdapter`, `ModelRouter`, and `AEXNGPTProvider`. Tool, identity, image, and coding branches have their own existing dispatch paths. `main.py` contains CLI and running-worker controls; it is not an additional neural model.

`configs/axen_local.yaml` selects native-only operation. `ModelRouter` uses the native provider for its native-only model roles. No `checkpoints/aexn_gpt/active_native.json` exists in this checkout; provider resolution selects `checkpoints/aexn_gpt/aexn_gpt_instruct.pt`. This is a source/configuration determination, not a claim to have inspected a running server's in-memory model. No live chat endpoint was called.

The production checkpoint contains **1,327,872** parameters, vocab 2,048, context 64, embedding 128, four layers and four heads. Its file is 5,339,304 bytes. Its SHA-256 remains:

```text
6a01e98b45b0714a2211195f7431b70797b2d5f055ef2ca64ffa74cc76dc6e3c
```

The examined GPT 2.0 checkpoints contain **29,549,568** parameters: eight layers, eight heads, embedding 512, FF dimension 2,048, context 256, vocab 4,096. Float32 model tensors occupy 112.72 MiB. The clean candidate file, including training state, occupies 338.35 MiB. All directly stored `.pt` files in the two GPT 2.0 directories were hashed before and after diagnostics; none changed. Candidate subdirectories were not recursively hashed.

Identity/greeting rules and tool results must retain their existing provenance. Their successful answers cannot count as native neural factual accuracy. Existing native-chat tests check that a hardcoded greeting is identified as rule based.

### Existing training infrastructure to reuse

`SupervisedTrainer`, `RunConfig`, `WindowDataset`, `PretrainingWindowDataset`, `response_metrics`, the existing checkpoint helpers, `TrainingService`, and the existing evaluation functions already supply:

- Raw-text causal pretraining and assistant-only SFT, with tokenizer/config vocabulary checks.
- AdamW parameter groups separating matrix decay from bias/norm parameters; configurable learning rate, betas, epsilon and decay.
- Token-weighted gradient accumulation, including partial final accumulation; clipping; CUDA FP16/BF16 autocast and scaling.
- Warmup/cosine or constant scheduling, validation intervals, early stopping, STOP-file cancellation, finite step/epoch limits and a trainer lock.
- Atomic checkpoint writing, dataset/run hashes, optimizer/scheduler/scaler state, sample order/cursor and random state.
- Candidate comparison, human-review deployment and rollback through an activation pointer.

These capabilities exist but several safeguards have gaps listed below. They are not all demonstrated by a passing unit suite.

### Confirmed infrastructure defects and gaps

1. **Trainer memory monitor is silently disabled.** `axen/training/trainer.py:148` calls `ResourceMonitor(soft_process_budget_mb=8192)`, but its constructor accepts `soft_budget_gb`. The diagnostic reproduces `TypeError: ... unexpected keyword argument 'soft_process_budget_mb'`. A broad exception handler sets the monitor to `None`; the subsequent resource checks are skipped. Stage launcher scripts separately instantiate a monitor correctly, but that does not repair this trainer integration. Parameter-size checks also occur after model allocation.
2. **Tiny-category exclusion can fail open.** `WindowDataset.sample_order:1414` and the pretraining equivalent replace all-zero weights with uniform weights. A one-record category with minimum size five still returns `[0]`. Category sizes are counted in windows, so a long singleton may also meet a threshold intended to mean five records. Shuffle/curriculum paths do not enforce this threshold. `RunConfig.validate` does not validate finite `sampling_alpha` or a positive integer minimum; a NaN alpha probe is accepted through the fallback.
3. **Resume omits early-stopping state.** `best_val_loss` and `patience_counter` are initialized afresh, absent from `save`, `save_best`, and `restore`. Existing checkpoint round-trip tests do not demonstrate interruption-equivalent early stopping. Best checkpoints are written within an update before all subsequent bookkeeping; exact continuation from those files needs a boundary test. Treat this as a separate concern from the saved sample-order/RNG support.
4. **Missing base files can change the intended initialization.** If a nonempty `base_checkpoint` does not exist but `model_config` exists, the trainer takes the new-model branch. Reject an intended continuation when its source is missing, rather than silently creating a fresh model.
5. **Licensing defaults are not evidence.** `clean_and_validate_record:70` assigns MIT when a label is absent. Several starter records use generic source names such as `public_knowledge`, `open_science`, or `transformer_spec` with license labels but no exact document/author/URL. These require provenance review; a default label cannot establish permission.
6. **Tokenizer identity is incompletely bound to checkpoints.** Run specifications contain tokenizer hashes, but inspected checkpoint payloads do not directly contain a tokenizer hash. Provider validation checks vocabulary size and state shapes, not a hash of the vocabulary/merge mapping. `validate_tokenizer_compatibility` accepts smaller vocabularies, and same-size vocabularies with different IDs are not detected. Keep existing production loading behavior during the audit; propose strict identity binding for future experimental artifacts with explicit legacy handling.

### UI, research, and autonomy limits

Source inspection confirms v2 SSE progress/result/error handling and frontend handling for empty responses and broken streams. The v2 endpoint streams words after generation completes; this is not neural token streaming. `is_unusable_response` permits numeric answers without considering the question, so a numeric answer to an explanation request can pass this syntactic filter. `health_check` checks artifact availability, not model competence. The native provider uses the latest user turn and optional system text; it does not directly encode full conversation history. These are limits to record, not reasons to redesign the interface during this audit. Conversation-switch races and all live SSE behavior were not browser-tested.

Public research and stored source knowledge remain distinct from changing neural weights. Current `public_learning.research_only=true` restricts worker claims to public study and blocks `BackgroundAgent.promote_pending`. However, configuration still contains `auto_apply_tested_changes=true`, enabled self-development, and enabled neural-training settings. `SelfDevelopmentAgent.run` includes a tested-proposal apply path. Do not remove research-only gating or interpret these latent paths as approval for self-modification. Future approval enforcement should be explicit at execution and promotion boundaries, not just dependent on a configuration flag. No worker or self-development cycle was started here.

The unintegrated `axen/model/streaming_inference.py` prototype was created during the preceding AirLLM investigation. It remains dormant, unvalidated and unconnected to the provider. It was preserved when the new audit-only prompt arrived. Streaming weights would address inference memory, not the observed knowledge/relevance failures; neither current model requires that architectural detour before the data work.

## Phase 1: measured existing corpus

Counts below were recomputed with the unchanged GPT 2.0 tokenizer. “Text tokens” encode raw document text, or `user + newline + assistant` for SFT; they exclude conversational formatting and added BOS/EOS. They are occurrences, not distinct tokens or independent documents. The datasets overlap by construction; **do not add their counts together as new knowledge**.

| Dataset | Train / validation / test records | Train / validation / test text tokens | Distinct vocabulary IDs across all splits |
|---|---:|---:|---:|
| aexn_pretraining_v1 | 44 / 6 / 6 documents | 360,144 / 77,049 / 42,316 | 3,378 |
| aexn_native_curriculum | 406 / 45 / 45 | 13,619 / 1,494 / 1,346 | 1,052 |
| native_broad_v2 | 2,155 / 233 / 258 | 51,144 / 5,764 / 5,620 | 912 |
| aexn_native_sft_v2 | 2,439 / 242 / 271 | 63,119 / 6,696 / 6,504 | 1,244 |
| aexn_native_sft_v3 | 2,438 / 241 / 270 | 63,082 / 6,668 / 6,476 | 1,211 |

All 15 split-file hashes match their existing manifests. Exact normalized whole-record text, prompt, ID and provided group-ID checks found zero cross-split collisions within these datasets. This does **not** establish source-family or semantic isolation.

### Data shortage and skew

The raw pretraining training split has:

| Category | Documents | Tokens | Share of training text tokens |
|---|---:|---:|---:|
| Modern English | 4 | 1,383 | 0.38% |
| Technical documentation | 24 | 340,998 | 94.68% |
| Supplementary Shakespeare | 16 chunks | 17,763 | 4.93% |

Only six modern-English articles exist across all three splits. They cover a narrow set of technical/scientific subjects; this is not a broad corpus across the ten requested domains. The Shakespeare chunks come from one underlying text and are randomly split as separate documents. All 56 raw documents lack `group_id`; source-family isolation is unverified. Splitting chunks from one work does not create independent source works.

Historical Stage 1 uses the four English training documents: eight windows. Its 50-update, batch-one, accumulation-eight run revisits one full eight-window epoch per update. Recomputed nonpadding next-token targets, including document EOS, are **1,387 per update and 69,350 over 50 updates**, versus 102,400 padded input positions. This is repeated exposure to 1,383 text tokens, not 69,350 distinct training tokens. Its existing report records training loss 0.3648 versus validation loss 6.5751 (gap 6.2103). The data shortage and measured overfitting support expansion; they do not prove that more steps on these documents will help.

### Isolation and template defects

The SFT v3 scan found **33 cross-split pairs with word-five-shingle Jaccard similarity at least 0.80**. Four records shorter than five words were outside this near-duplicate check. This is a lexical diagnostic, not a complete semantic deduplicator.

For example, training `broad_00350` asks “AXEN, Correct: I did not went” and validation `axen_0015` asks “Correct: I did not went”; both answer “I did not go.” Their group IDs are `fact_english_5` and `english_5`, respectively. Another training/validation pair changes only the “AXEN,” prefix on “Explain a difficult idea simply.” Therefore local group-ID disjointness misses aliases of the same underlying recipe. These are confirmed evaluation-isolation defects requiring canonical recipe groups across source datasets.

SFT v3 training includes **852 numeric-only answers out of 2,438 records (34.95%)** and 56 answers containing code fences. The most frequent normalized training answer is `0` (69 records). Numeric answers can be valid arithmetic labels; they need task-aware balance and isolation, not blanket deletion. The prior clean report counts numeric answers with a narrower regex; its figure is not interchangeable with this audit's signed/decimal-aware count.

Using the **actual** v3 window sampler, seed 1337, alpha 0.5 and minimum five, the first 400 draws exclude both singleton categories, draw one record at most five times, and supervise **4,593 answer tokens**. The earlier report's separate row-based seed-42 simulation reports maximum three repetitions. Neither is a universal bound; the real sampler uses replacement, and long-answer window amplification needs record-level tests.

Formatted v3 SFT contains 95,422 / 9,857 / 10,052 total tokens and **27,493 / 2,960 / 2,625 supervised answer tokens including EOS** for train/validation/test. Reporting 400 × 256 = 102,400 positions as answer-token exposure would substantially overstate the actual first-400-window measurement.

### License and attribution evidence

| Source | Local evidence | Assessment before future inclusion |
|---|---|---|
| CPython documentation | `training/python_corpus_v1/raw/LICENSE`, `Doc__license.rst`, `Doc__copyright.rst`; raw source snapshots; v3.13.0 provenance | License text is present. Preserve the full notices and distinguish documentation/example terms; do not replace this with a generic MIT label. Complete file-to-source/hash and attribution review before export. |
| Transformer educational repository | `training/github_transformer_v1/upstream/LICENSE`, manifest commit `888a2e2c9c10a5ae0bdf3c0fba9647f1e8eebf0e`, upstream-path hashes | Local Apache-2.0 evidence and source mapping exist. Educational material is a narrow technical supplement, not a general-language corpus. No upstream code was executed here. |
| Authored English/articles and deterministic curricula | In-repository text/builders and CC0/MIT declarations | Record exact authorship/origin and dedication in a source registry. Existing labels alone are not an independent rights audit. |
| Generic starter attributions | Labels such as `public_knowledge`, `open_science`, `pytorch_docs` | Precise source, attribution and applicable license are not established by these generic names. Exclude from the proposed approved snapshot until resolved. |
| Shakespeare | Historical text, metadata and Public Domain labels | Preserve historical artifacts. Current metadata is not a complete edition/source/rights record. Review provenance for future inclusion and exclude from the proposed conversational baseline. |

This was an offline evidence assessment. No external license verification or new acquisition occurred. No record was moved to quarantine; the plan proposes writing exclusion decisions into a new snapshot without modifying originals.

## Phase 2: tokenizer and architecture diagnostics

Both existing tokenizers load with PAD/UNK/BOS/EOS IDs **0/1/2/3**. Base serving prompt tokens match `instruction_tokens` through the prompt boundary. Ordinary English, Python, mathematics, science and a Unicode probe round-trip with zero unknown tokens.

| Small fixed probe | GPT 1.0 tokens | GPT 2.0 tokens | GPT 2.0 tokens per whitespace word |
|---|---:|---:|---:|
| English, 108 characters | 40 | 33 | 1.94 |
| Python, 50 characters | 30 | 23 | 3.29 |
| Mathematics, 104 characters | 51 | 45 | 1.96 |
| Science, 107 characters | 49 | 24 | 1.71 |
| Unicode, 16 characters | 32 | 32 | 8.00 |

These are measured fixed probes, not representative corpus-wide language efficiency. They show fragmentation, especially outside English, but do not justify replacing either tokenizer. Literal `<BOS> hello <EOS>` does **not** round-trip: the backend interprets reserved strings as special tokens, and adding wrappers produces duplicate BOS/EOS IDs. The tokenizer's unconditional reversibility claim has this exception. Future data validation should detect literal reserved markers and define an explicit policy without changing trained token mappings.

Production context is only 64 tokens. Provider budgeting omits optional system text when it cannot fit and truncates long user questions from the left. It also caps generation to remaining capacity, whereas the foundation generator itself can slide the context. Tests cover these behaviors. Base prompt consistency is verified; long SFT sliding windows and production's more restrictive output cap are not identical serving policies. The optional `CONTEXT:` system prefix also differs from the base SFT format.

The model uses learned absolute positional embeddings; pre-layer-normalized attention and FF residuals; scaled dot-product attention; upper-triangular causal masking; GELU FF blocks; dropout; final normalization and an untied biased LM head. The GPT 2.0 head dimension is 512/8 = 64. Next-token targets are shifted by the datasets, not shifted again in loss. Padding labels use -100. Assistant prompt masking and EOS supervision pass the existing tests.

The CPU forward diagnostic returns logits `[2,12,4096]`; changing positions 6 onward changes earlier logits by **exactly 0.0** in evaluation mode. No KV cache is implemented in the foundation generation loop: it recomputes the retained prefix each token. That affects latency, not whether training supplied factual knowledge.

`_init_weights` defines a normal standard deviation of 0.02, but the model constructor never applies it. A fresh diagnostic embedding has standard deviation **1.0021**, consistent with PyTorch's default embedding initialization. This is a confirmed mismatch with the apparent initialization intent, not proof of the cause of semantic failures. Any repair must apply only to newly initialized experiments and must never rescale loaded checkpoints. Compare gradient/activation statistics before choosing an initialization change.

### Retain architecture versus create another family

Retaining 29.55M preserves all checkpoint/tokenizer compatibility and isolates data/training fixes. Float32 parameters plus gradients and two Adam moments have an approximate **450.9 MiB** tensor-state floor, excluding activations, CUDA workspace, checkpoint loading and other processes. Actual fit must be measured before a training run. A larger model would increase storage, optimizer memory and per-token computation while the English corpus remains four training documents. A smaller model might enable faster ablations but would require fresh training and another baseline. Neither change is justified now. No throughput estimate for a different architecture was measured.

## Model evidence: report versus fresh diagnostics

The preserved clean experiment starts from `checkpoints/aexn_gpt_v2/phase5_stage3_step_50.pt`, produces `checkpoints/aexn_gpt_v2_stage3_clean/phase5_stage3_clean_step_50.pt`, and uses SFT v3 for 50 updates at learning rate 0.00003. Its existing report records:

- Validation response loss **3.45859298**, answer-token accuracy **0.38547297**, perplexity **31.77224080**.
- Factual-keyword score **0**, question lexical relevance **0**, cross-prompt repetition **45%**, Shakespeare frequency **0**, numeric-answer rate **20%** over the evaluated cases.
- Historical duration **56.71 seconds**, reported peak process RAM **1,527.67 MB** and allocated VRAM **605.43 MB**. These are old measurements, not new audit training results or total system/GPU usage.

Existing raw examples include:

| Question | Clean candidate's recorded greedy output |
|---|---|
| What is mathematics? | A dictionary maps keys to axen atom. |
| What is artificial intelligence? | A list. |
| Explain gravity. | -1 |
| What is Python programming? | A dicts a value. |

Fresh CPU inference against the **production GPT 1.0** checkpoint, greedy decoding and maximum 24 tokens, also fails these diagnostic questions. For mathematics the unedited output is `ing, and, and, and, and, and, and, and, and, and, and, and,`; for gravity it is `s, and, and, and, and, and, and, and, anding.` All six raw outputs and exact provider prompts are preserved in `raw_inference.json`. None of these prompts was truncated. These are reused diagnostic probes, not an untouched final benchmark. No new factual accuracy score is claimed.

The existing factual measure is keyword coverage, not independently verified semantic truth. Lexical relevance can reject a correct paraphrase or reward irrelevant word reuse; fluency heuristics are also imperfect. The twenty-question clean suite has been repeatedly inspected during model selection. “What is an algorithm?” and variants occur in existing test splits, and historical curricula also overlap between experiments. Do not advertise this set as a pristine final evaluation. A new, operator-reviewed, source/group-isolated sealed final set is required before a production claim; do not add its answers to training.

## Verification and limitations

Commands ran through RTK and the existing `.venv`. Two CPU threads were used in combined Python test launchers. Temporary files were kept in the audit output directory.

| Check | Result |
|---|---|
| `test_aexn_gpt_v2_stage3.py`, `test_phase5_generalization.py`, `test_native_chat_quality.py` | **46 passed**, 8.80 s |
| `test_resource_monitor.py`, non-training `test_instruction_data.py` cases, two pretraining data/alignment tests | **34 passed, 1 failed, 1 deselected**, 2.27 s |
| Isolated rerun of failed process-preservation test with direct `-m pytest` launcher | **1 passed**, 4.37 s |
| `python -m compileall -q axen` | Exit 0 |
| `node --check app/ui/static/js/app.js` | Exit 0 |
| Local corpus/checkpoint/causal probes | Completed; protected hashes unchanged |

The combined-launch failure is `TestPreservationOfExternalProcesses.test_verify_external_process_preservation_returns_safe`: `verified_isolated` was false. The direct isolated rerun passed. Process protection matches substrings across names, paths and full command lines, and `get_process_tree` always includes its root; this makes a launch-context-sensitive classification plausible. The exact matching field was not captured during the failed run, so the cause is not established. Do not report the entire suite as unconditionally green or weaken protection to satisfy the test. The test made classification queries; it did not terminate processes.

The diagnostic process recorded PyTorch **2.6.0+cu124**, Python **3.13.15**, RTX 3050 Laptop, 4,095.5 MiB VRAM and approximately 16,106 MiB system RAM. Its first snapshot had 3,567 MiB RAM available and 3,303 MiB GPU memory free; availability varies. Its recorded peak working set was about **559 MiB** and its CUDA tensor allocation **0 MiB**. These are audit-process measurements, not training peaks or all-process usage. No other application was stopped.

Full application, browser, long-duration memory, training resume, model-promotion and complete regression suites were not run. No improvement is inferred from unit-test success. The memory integration and exclusion defects are demonstrated by diagnostics even though their missing regression tests currently pass.

## Proposed file-by-file implementation, pending approval

| Existing file or artifact | Proposed bounded change | Required evidence |
|---|---|---|
| `axen/training/trainer.py` | Correct monitor argument; report initialization failure explicitly; check budgets before expensive allocation; reject missing continuation source; persist early-stopping state and define checkpoint boundary semantics. | Mocked low-memory stop before update; absent-source rejection; interrupted/uninterrupted early-stop and sample-order equivalence on temporary toy runs after training-test approval. |
| `axen/training/config.py` | Validate finite smoothing alpha in documented range, positive record-count threshold, and finite resource limits. | Reject NaN/invalid values; preserve existing valid configs. |
| `axen/training/dataset.py` | Reuse builders and window datasets; resolve cross-source recipe aliases; enforce record-level category thresholds; fail on no eligible samples; perform exact/near-duplicate and parent-document grouping before splits; retain source evidence; stop inventing license labels. | Actual sampler draw accounting including multiwindow answers; 33 detected duplicate pairs resolved or excluded in a new snapshot; no excluded records drawn. |
| `axen/model/instruction_data.py` | Preserve validated shift/masking/EOS windows; extend split validation to canonical source/recipe groups and reserved marker policy. | Existing target/context tests plus cross-source alias and literal-marker cases. |
| `axen/model/foundation.py` | Preserve architecture and loaded weights. Review/init-test fresh-model initialization; add explicit tokenizer identity metadata support without changing the vocab. | Causal and shape tests; new-model initialization measurements; unchanged loaded-checkpoint outputs/hashes. |
| `axen/training/checkpoint.py`, `trainer.py` | Extend future checkpoint metadata with tokenizer identity, dataset version/hashes, parent source, and objective. Use existing atomic saves. | Strict identity checks; explicit compatibility path for legacy files; do not overwrite historical checkpoints. |
| `scripts/build_native_corpus.py` and current builder entry points | Extend the existing corpus preparation path rather than adding another builder/trainer. Write source registry, exclusion reasons, verified license snapshots and actual token counts for a new version. | Reproducible manifests; measured document/group/near-duplicate isolation; old datasets unchanged. |
| New `training/aexn_foundation_v1/` snapshot | Only after explicit acquisition approval: coherent modern exposition across English, general science, math, CS, Python, physics, biology, geography, history and everyday reasoning. Exclude Shakespeare from the initial active mixture. | Train/validation/test files, tokenizer hash/version, distinct documents, unique vocabulary IDs, occurrence counts, per-domain/source counts, licenses and verified split isolation. |
| `axen/training/evaluator.py`, existing generalization and response-quality helpers | Separate loss/accuracy from heuristic relevance and factual review; record raw responses, prompts, source checkpoint and provenance; distinguish development probes from a sealed final set. | Clearly wrong but keyword-rich and correct paraphrase cases; no training/reference leakage; human factual review of diagnostic samples. |
| `scripts/run_aexn_gpt_v2_phase5.py` and current config/run-spec path | Reuse `SupervisedTrainer` for staged pretraining; unique run IDs/directories, explicit source hashes, measured exposure, resource/deadline bounds and no implicit next-stage launch. | End-to-end bounded smoke report only after approval. |
| Existing training/data/resource tests | Add focused regressions for confirmed gaps above; preserve evaluation references. | Record both pass/failure evidence and untouched production artifacts. |
| `app/ai/*`, `app/ui/*`, evolution modules | No production-routing or interface redesign in the proposed initial training patch. Keep provenance and research-only gates. Separately review execution/promotion approval boundaries before any future self-improvement work. | Routing/checkpoint hashes; source-versus-neural attribution; no automatic activation. |

### Proposed pretraining sequence and explicit gates

1. **Repair and approve sources first.** Resolve safeguards and isolation on existing data. Produce a source shortlist with exact source/license/attribution evidence for approval before any download. Initial corpus target for planning: 1–5 million deduplicated modern expository training tokens across all ten domains, with independent held-out source/parent groups. This is a proposed pilot target, not existing data or a capability guarantee. Count actual documents after acquisition rather than inventing a total.
2. **Request a bounded smoke run.** Retain 29.55M/4,096/256; batch one, accumulation eight, AdamW lr 0.0003, betas (0.9,0.999), eps 1e-8, decay 0.01, clip 1.0, FP16, five warmup updates, validation/checkpoint every five, maximum **25 updates or five minutes**, whichever ends first. Enforce at least 1,536 MiB system RAM available, 8 GiB process-tree soft limit, and a proposed 2.5 GiB allocated-VRAM cap plus a free-memory check. Do not kill unrelated processes. Stop cooperatively and retain resumable state.
3. **Measure before scaling.** At full windows the smoke ceiling is 2,048 input positions/update and 51,200 positions total; log actual nonpadding next-token targets separately. Do not equate this with distinct corpus tokens. Select a compatible historical pre-SFT source checkpoint only after lineage review; an alternative fresh initialization is a separately approved ablation, not an automatic second run. Save all output in a new experiment directory and never overwrite the listed checkpoints.
4. **Return the smoke report for a second approval.** Report actual documents/tokens, repeated exposure, step time, projected duration using measured throughput, peak RAM/allocated and free VRAM, checkpoint footprint, validation loss and raw held-out-source prose. No new smoke timings or training loss were measured in this audit. The old 56.71 s SFT timing cannot predict document-pretraining throughput reliably.
5. **Then stage A/B/C/D separately if approved.** Modern prose first; science/math next; technical continuation after that; repaired instruction SFT last. For illustration only, one pass over a 1–5M target-token corpus at an ideal 2,048 valid tokens/update needs approximately 489–2,442 updates; padding/window boundaries increase the required count. Use measured validation to set learning rate and stop budget. Every larger run and model promotion requires approval. Do not promise ChatGPT-level capability from this model size or corpus.

### Risks and rollback

Risks include corpus contamination, ambiguous provenance, catastrophic forgetting of earlier behavior, overfitting small heldouts, code/numeric-template domination, and RAM pressure during checkpoint loads. Source-family splitting can materially shrink the current usable corpus; that is preferable to claiming held-out performance from aliases. Hash equality alone cannot prove semantic data quality.

Use only new versioned snapshots and run directories for future experiments. Keep GPT 1.0, both tokenizers and all historical candidates immutable. No deployment is included in this plan. A rejected candidate requires no production rollback because it never becomes active. If a later explicitly approved deployment occurs, reuse the existing reviewed activation-pointer rollback and restart procedure. Do not reset the working tree: preserve the index and isolate any future revert to precisely reviewed patch hunks, accounting for preexisting unstaged edits.

## Changes made and stopping point

This audit adds this report and the diagnostic/test evidence under `outputs/native_initial_audit_20261019/`. It does not repair runtime modules or create a new training dataset. The preceding dormant streaming prototype remains unintegrated. Protected source files, checkpoint files, tokenizers, dataset split hashes and the Git index are checked again in `verification.json`.

**Decision: needs more evidence; no candidate promoted. Await explicit approval for the proposed foundational training repairs/expansion and separately approved source acquisition or training.**
