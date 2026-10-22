# Expanded public-source study

19 October 2026. Agent 2's existing public-study workflow now covers neural
learning, English grammar, Hindi, Spanish, French, German, Japanese, Mandarin
Chinese and Arabic. This expands shared reference knowledge, not neural weights.

## Changes

- `configs/autonomy.json`: retained the original four sources; added five study
  groups for neural learning, English, Hindi, European languages and Asian/Arabic
  writing/grammar. Added ten broader discovery topics and source-catalog entries.
  Public internet discovery and research-only operation remain enabled.
- `axen/evolution/public_learning.py`: free discovery slots rotate by study
  interval so later languages are not permanently excluded by the fixed plan.
  In research-only mode the present nine fixed groups leave one discovery topic
  per scheduled batch. Topics rotate through all ten subjects over ten intervals.
  Existing explicit-source boundaries and GitHub-only mode remain intact.
- `tests/test_curated_study_handoff.py`: made source-plan assertions accommodate
  expansion; added language/topic coverage, discovery fairness, and retained
  resource/access-boundary checks.

The scheduler remains bounded to ten jobs per batch, existing one-hour sessions,
at most five sources and 25 requests per study, and its resource/foreground-chat
guards. A queued batch is not a guarantee that every job completes in one
session. Study text stays unverified reference material with provenance and is
not automatically eligible for model training or executable instructions.

## Actual collection

A bounded foreground collection reused `PublicStudyAgent`, `LearningStore` and
`KnowledgeManager`; no new background agent or trainer was created. Nine new
reference pages were successfully read and stored:

- [PyTorch automatic differentiation](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)
- [English grammar](https://en.wikibooks.org/wiki/English_Grammar)
- [Hindi](https://en.wikibooks.org/wiki/Hindi)
- [Spanish](https://en.wikibooks.org/wiki/Spanish)
- [French](https://en.wikibooks.org/wiki/French)
- [German](https://en.wikibooks.org/wiki/German)
- [Japanese](https://en.wikibooks.org/wiki/Japanese)
- [Mandarin Chinese](https://en.wikibooks.org/wiki/Chinese_(Mandarin))
- [Arabic](https://en.wikibooks.org/wiki/Arabic)

Wikibooks is community-authored material, not independently verified ground
truth. Most language pages are introductory material about the target language
written in English. Only bounded page excerpts were collected, not complete
textbooks, language datasets, or full courses. No permission for neural-training
reuse is inferred from public availability.

Initial D2L reads failed because its robots URL redirected to an HTML index;
the reader's redirect rule was preserved. The active neural study group now uses
the reachable PyTorch reference. The British Council grammar source timed out in
both attempts; its configured English group also includes the reachable
Wikibooks grammar page. Failures remain recorded rather than counted as learning.

Each foreground pass had a 180-second deadline, a 1.5 GiB process-tree soft limit,
at least 1,536 MiB available RAM, at most five sources and twelve requests per
study, plus existing byte/time/robots checks. It did not load a neural model,
execute downloaded examples, install packages, or alter production checkpoints.

## Existing running worker

Ten broader research topics were successfully queued through the running AEXN
operator API. The observed worker was in LEARNING mode with 3,415 seconds left
in its bounded session and status `chat_paused`. These goals were accepted, not
reported as completed. The worker yields while foreground chat is busy and may
defer work when resources are low or its session budget expires.

The existing running worker was not stopped or replaced. Restart AEXN normally
once to load the new persistent reading plan and scheduling change. The collected
references and queued goals are already saved in the existing stores. No Codex
automation or second background service was created.

## Verification and limits

The focused regression suite passed **93 tests in 17.10 seconds**. Modified
scheduler compilation passed. The configuration subsequently received the
reachable-source replacements above; it was validated by the successful retry
collector. The Git index, production and examined experimental checkpoints, and
both existing BPE tokenizers remained unchanged. No training updates occurred.

Evidence is under `outputs/expanded-study-20261019/`: `before.json`,
`collection-report.json`, `collection-retry-report.json`, `live-queue.json`,
`tests.xml`, and `verification.json`. The two collector files are execution
evidence reusing the existing agent, not another trainer or autonomous worker.

The answering agent can use relevant saved references with citations. Merely
collecting these pages does not demonstrate neural understanding, language
fluency, translation quality, or improved English generation. Existing keyword
and embedding retrieval has English/ASCII limitations; direct queries in all
target scripts have not been implemented or validated by this change. UTF-8
source text is preserved, but broad multilingual retrieval and neural training
still need separate implementation/evaluation. All prior training approval and
human model-promotion requirements remain in force.
