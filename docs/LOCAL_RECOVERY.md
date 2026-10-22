# Local response recovery — 21 October 2026

Open the existing AEXN interface at http://127.0.0.1:8000. Start it later with `npm start` from the project directory. Ask **What can you answer?** for the bounded topic list.

## What changed

The existing unified, legacy, and streaming chat endpoints share a local deterministic answer path. Nineteen authored reference entries cover greetings, help, mathematics, gravity, the blue sky, water, photosynthesis, Earth's orbit, computers, RAM, CPU, Python, algorithms, nouns, verbs, the English alphabet, thanks, response-mode disclosure, and wellbeing greetings. Exact supported questions and aliases are in `app/ai/everyday_answers.json`. Matching normalizes case, whitespace, and terminal sentence punctuation, and requires the whole question. Unsupported wording receives an honest limitation; incomplete questions request clarification. A matching word alone cannot retrieve an answer to a different question.

Each answer visibly says that it is deterministic and not native GPT output. It cites its local entry; metadata and saved assistant turns carry the source, entry ID, corpus version, and `neural_generated: false`. The reference consists of original short explanations dedicated under CC0-1.0, rather than copied passages from the training corpus. These are authored references, not externally verified or human-approved neural quality results. Unknown replies cite the fixed clarification rule, not a nonexistent factual source.

Known answers are selected before neural loading, general library search, and coding explanation dispatch. Unmatched ordinary conversation and explanation requests receive limitations rather than unreliable native generation. Existing explicit tool requests, attachments, identity, model-status requests, code creation/edits and code follow-ups retain their existing routes. Those routes do not gain general fluency from this change. The native adapter also now tries its existing study-library retrieval before loading neural weights. Local deterministic answers do not enter automatic answer review. Automatic learning startup and the background evaluator are disabled in `configs/autonomy.json`; manual tools remain available.

## Diagnosis and preservation

The existing Step 3671 investigation found a weak learned English distribution and transcript/answer-objective and serving-format mismatches, rather than corrupted tokenizer IDs or a broken causal mask. That is historical diagnostic evidence, not a fresh neural quality evaluation. The serving provider defaults to the older `checkpoints/aexn_gpt/aexn_gpt_instruct.pt` and `data/shakespeare/aexn_bpe.json` when no active pointer exists; the Step 3671 candidate is still marked research-only with pending human acceptance. No candidate was promoted or substituted. Deterministic recovery does not depend on either checkpoint.

`outputs/recovery_20261021/preservation.json` records exact SHA-256 matches against the earlier diagnostic for seven files: Step 3671, its preceding selected checkpoint, the v2 tokenizer, follow-up progress and plan, and train/validation files. Read-only CPU memory mapping confirmed all 134 AdamW parameter states at optimizer step 3671. The checkpoint's block-local step is 30. No model was constructed for this check. No training, checkpoint/tokenizer rewriting, protected-test reading, pretrained download, cloud inference, or new webpage was performed.

## Verification and limits

Recovery tests check every curated alias, representative facts, provenance, incomplete and unknown questions, resistance to keyword-only false matches, session persistence, both SSE interfaces, legacy HTTP send/receive, and preservation of explicit tool routing. Existing interface/tool regression checks include calculation, files, code execution, identity, image-route wiring, documents, project proposals, and coding follow-ups. Neural/image generation in routing tests uses existing mocks; passing those checks does not establish generated-answer quality.

Five live HTTP checks covered greeting, water, gravity, clarification, and an unsupported question. They passed through the existing running interface without saving test messages, including after the final server restart. Recorded complete-request times were approximately 121–139 ms on this machine (`outputs/recovery_20261021/live_results.json`). This is an idle-machine sample, not a latency guarantee. The separate in-process legacy and both streaming endpoint checks also passed. The final focused run passed all 51 checks; records are in `outputs/recovery_20261021/final_tests.xml`.

An initial broader run had 77 passing tests and one code-follow-up failure caused by recovery intercepting a contextual edit. The dispatcher now preserves code-follow-up precedence; the failing test and the direct follow-up routing test were rerun with the recovery suite after the fix.

General neural English fluency, arbitrary question answering, professional advice, current information, arbitrary paraphrases, and reliable neural code generation remain unsupported by this recovery. Existing tool/generation routes outside the local reference can still fail or produce poor output. The deterministic path avoids inference model/optimizer allocation, but total system RAM usage was not profiled. Exact per-task Codex credit consumption is not available from these checks.
