# Native English learning result — 21 October 2026

The learning pipeline is corrected and can memorize complete answers in an isolated check. The approved 100-update pilot finished, but **the candidate still failed useful question answering: 0 of 10 development questions received a correct useful answer. It was rejected, with original research/production selections preserved.**

## Implemented changes

- Added one canonical `USER: ...\nASSISTANT: ` formatter shared by native serving, foundation chat, and SFT instruction encoding.
- Reused the existing `WindowDataset` and assistant-only instruction windows in a dedicated research runner. Historical transcript trainers and their frozen run specifications were left intact. The new runner never instantiates a loader that opens protected test data.
- Verified every new record masks user/prompt targets, supervises the complete answer, retains EOS even for short answers, and ignores padding. Loss is summed and divided by all valid assistant targets across the accumulated microbatches, rather than averaging unequal microbatch means.
- Added a generation guard at next-speaker labels. Learned EOS and forced speaker-boundary stopping are recorded separately. The architecture, vocabulary, tokenizer JSON, and historical checkpoints were preserved.
- Used mmap plus meta-device loading to avoid constructing a temporary CPU model before loading its weights. Resource guards require at least 1 GiB of available system RAM and cap CUDA allocation at 3 GiB. No pretrained weights or cloud inference were used.

## Versioned dataset and review

`training/answer_english_20261021_v1` has **1,280 training records / 441 groups** and **142 development records / 58 groups**, including ten newly authored development questions. It reuses only existing CC0 source **training** records; no protected test or benchmark file was opened. Whole groups and exact prompts are disjoint between the new splits. Historical training exposure to reused source material is not excluded.

The curriculum covers greetings, clarification, conversation, elementary explanations, grammar, and arithmetic. Much of its factual content concerns introductory computing. It has controlled variations of underlying concepts and limited general-world coverage. Agent/template review and deterministic checks are recorded explicitly; **independent human review has not occurred**. Arithmetic labels were recomputed, transcript boundaries/repetitive answers rejected, and context-dependent/overstated answer groups removed. The builder refuses to overwrite a dataset version.

## Tiny learning gate

The first attempt stopped before any optimizer update because loading the model left only **389 MiB RAM** available. Its failure record was preserved separately. At the user's direction, reversible working-set trimming freed RAM without terminating applications or discarding unsaved work: reported free RAM rose from 2,003 to 3,855 MiB. The AEXN server was temporarily stopped and later restored.

The second attempt used the full **29,549,568-parameter architecture**, original 4096-token tokenizer, and context 256. Its isolated fresh AdamW optimizer and tiny-fit weights were discarded before the research pilot. After **10 updates**, answer loss fell from **4.9216 to 0.04054**. All six training questions generated their complete reference answers and a learned EOS:

| Question | Actual native output |
| --- | --- |
| Hello. | Hello. How can I help? |
| What is water? | Water contains hydrogen and oxygen. |
| What is a noun? | A noun names a person, place, thing, or idea. |
| What is RAM? | RAM holds working data temporarily. |
| Fix it. | Please describe the problem. |
| Thank you. | You are welcome. |

This demonstrates small-set memorization and correct plumbing. It does not demonstrate general fluency or transfer these six memorized answers into the pilot checkpoint.

## The one approved pilot

The pilot restarted from original Step 3671, not the tiny-fit model. All **134 AdamW parameter states** were restored and checked tensor-for-tensor, with counters at 3671. It used context 256, FP32, two examples per microbatch and two accumulation steps. Trailing padding was omitted from computation without shifting real positions or removing EOS targets. Sampling used two conversation, one English and one arithmetic record per optimizer update.

The explicitly new learning-rate schedule warmed up for ten updates to 1e-4 and then remained constant. Validation ran every ten updates. Nonfinite loss/gradients, resource problems, three validations exceeding baseline loss by 10%, and a 20-minute pilot wall limit were stopping conditions. The pilot completed exactly **100 updates**, with no automatic continuation. Recorded peak allocated CUDA memory was approximately **580 MiB**.

| Native checkpoint | Development answer cross-entropy |
| --- | ---: |
| Original Step 3671 | 5.383993 |
| Best candidate, pilot update 80 / cumulative AdamW step 3751 | 2.991638 |
| Final checkpoint, pilot update 100 / cumulative step 3771 | 3.018019 |

The approximately **44.4%** lower development loss at update 80 did not yield correct answers to the ten novel development questions.

## Actual answer quality

All ten complete candidate outputs, the original outputs, references, stopping reasons, and per-answer agent grammar/coherence/relevance judgments are in `outputs/training/runs/answer_english_20261021_v1_run02/TEN_NATIVE_ANSWERS.md`. No deterministic recovery, retrieval, or templates were called during generation. Both checkpoints used the same ten questions, greedy decoding, 96-token cap, repetition penalty 1.05, and speaker guard.

| Observation on ten prompts | Step 3671 | Best candidate |
| --- | ---: | ---: |
| Correct useful answers, agent inspection | 0 | 0 |
| Exact reference matches, automatic | 0 | 0 |
| Learned EOS stops | 0 | 10 |
| Forced next-speaker stops | 10 | 0 |
| Nonempty outputs | 2 | 10 |
| Mean within-answer repeated-trigram fraction | 0 | 0 |

The baseline's empty outputs are failed answers stopped at an attempted next-speaker label. They are not evidence of good repetition behavior. The candidate produces short, more readable surface forms, but has severe cross-question repetition and irrelevant responses: “I am AXEN AI.” occurs three times and “No.” occurs three times. It also generates false arithmetic (“2 plus 3 is 1.”) for an island question. EOS/turn behavior improved; factual relevance did not. Qualitative judgments are **agent observations, not human review or a standardized grammar benchmark**.

## Tests, preservation, and current state

The final focused run passed **48 checks**, including the new pipeline and existing deterministic recovery tests. The earlier existing instruction-data suite also passed (13 checks). The full repository suite was not run. Test evidence: `outputs/answer_english_final_tests.xml` and `outputs/answer_english_pipeline_tests.xml`.

Seven protected files still match the earlier diagnostic SHA-256 values, including original Step 3671, its predecessor, the tokenizer, and follow-up plan/progress/data files. Original Step 3671 still contains 134 AdamW states at step 3671. Evidence: `outputs/recovery_20261021/preservation.json`. No active checkpoint pointer or existing research selection was changed. New candidate files are research artifacts only; no production activation occurred. Deterministic recovery remains available in the same interface.

The confirmed masking, EOS inclusion, formatting and turn-stopping defects now have a working tested path. Remaining obstacles are weak semantic generalization and inadequate useful answer coverage. This small, partly templated curriculum and 100-update pilot exposed those limits; they did not resolve them. More automatic training is not authorized. A longer run alone cannot be assumed to fix meaning or correctness.
