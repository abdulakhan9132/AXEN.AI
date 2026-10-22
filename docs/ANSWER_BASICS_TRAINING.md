# Native short-answer training, 18 October 2026

The operator asked to teach the existing native model to answer questions like
ChatGPT. This experiment targets basic short answers; it cannot establish
ChatGPT-level reasoning or general conversational ability.

The active checkpoint has 1,327,872 parameters, a 2,048-token vocabulary and a
64-token context. The active checkpoint is used as the starting point and is not
overwritten. No external model or inference service is substituted.

## Curriculum and checks

`scripts/build_answer_basics.py` creates `training/answer_basics_v1/`: 232 train,
40 validation and 40 test records. There are 58 taught question groups and 10
groups in each held-out split. Each group has four prompt variants. These
variants are templates, not independent examples. Subjects include answering
directly, clarification, uncertainty, factual explanations, arithmetic and simple
Python functions. The assisting model authored the labels; they have teacher
self-review, not independent human verification. Arithmetic answers were checked
and authored Python examples parsed without executing generated code.

Prompt and group splits are checked for overlap, and the existing 32-case broad
benchmark is kept out of all training splits. Concepts may overlap earlier
datasets, so these are not universally unseen concepts across the model's
lifetime. The builder refuses to replace a different existing dataset.

`configs/native_training_answer_basics.json` configures at most 800 CUDA updates,
batch size 4, accumulation 2, context 64, FP16 and learning rate 0.0003. The runner
requires at least 768 MB free RAM and 1 GB free CUDA memory before starting. A
cooperative guard writes the trainer stop signal below 256 MB free RAM. It never
terminates other applications. The candidate, fixed benchmark, provenance,
metrics and optimizer state are stored in a separate existing-service run.

The supplementary audit generates answers to six taught and six held-out
questions using greedy decoding, comparing actual strings to authored references
and checking excessive word repetition. Exact match can reject valid paraphrases;
fluent or non-repetitive text alone is not evidence of correctness. The existing
deployment gates remain unchanged.

## Related routing fix

The screenshot request, "Read this repository's README and explain ...", was
classified as a local mixed file task before URL handling. URL-bearing requests
now bypass that local mixed-task heuristic. Local read-and-explain requests
retain their existing pipeline. Regression tests exercise the exact screenshot
request with the repetitive model output and verify that the real retrieved
source is preserved instead.

58 focused dataset, routing, web and agent-loop tests passed. The Git index
remains unchanged; no staging, commits, pushes or Phase 4 work were performed.

## Actual result

Run `20261018T161858_18b5d874` completed all **800/800** updates on CUDA. Its
checkpoint, frozen dataset, metrics, configuration and reports are under
`outputs/training/runs/20261018T161858_18b5d874/`.

| Measurement | Active baseline | Candidate |
| --- | ---: | ---: |
| Validation response loss | 6.5102 | 5.2829 |
| Test response loss | 6.6515 | 5.3047 |
| Fixed broad generation benchmark | 0/32 | 0/32 |
| Supplementary taught-question exact match | 0/6 | 0/6 |
| Supplementary held-out exact match | 0/6 | 0/6 |

Candidate outputs remained garbled. For example, "What is a function in
programming?" produced "A files and repeats a task." This is not merely an
exact-match evaluator rejecting a valid paraphrase. Reducing repetition or loss
did not produce a useful general question-answering assistant.

The deployment gate **rejected** the candidate. It was **not activated**. The
supplementary audit verified that the active checkpoint hash remained unchanged.
See `report.json` and `answer_quality_audit.json` inside the run directory.

This experiment does not fulfill ChatGPT-like question answering. The weak native
language foundation and very small context remain material constraints. Further
capability work needs a substantially stronger language foundation and independent
answer evaluation; another prompt, restart or access to additional websites does
not supply that capability. No automatic retraining loop was introduced.
