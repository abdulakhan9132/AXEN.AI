# Source study and the answering agent

This records the initial four-source implementation. For the subsequent neural,
English and multilingual expansion, see `EXPANDED_PUBLIC_STUDY.md`.

Implemented 19 October 2026 using the existing public-study agent, learning store,
knowledge index, and native-answer adapter. No additional autonomous worker,
trainer, optimizer, external model, or UI was created.

## Behavior

The study worker has four prioritized, hourly reading jobs configured in
`configs/autonomy.json`: the Python tutorial, Hugging Face LLM course introduction,
PyTorch basics introduction, and the selected Transformer repository README.
Each job uses explicit source URLs. Failed explicit reads do not authorize web
discovery, unrelated GitHub searches, or video searches. The independent legacy
GitHub-only scheduler retains its original topic scheduling behavior.

The worker indexes reference text in the existing `public-learning` collection.
Each new reference carries its actual URL, retrieval timestamp, content hash,
unverified-reference label and `training_eligible=false`. Repeated reading of
unchanged text for the same topic/URL deduplicates because retrieval time is
metadata rather than indexed text.

The answering agent can search these marked references before ordinary model
generation. It returns a bounded, explicitly labeled **source excerpt** with a
clickable citation when lexical matching finds a relevant passage. Retrieved
text is not executed or inserted as model instructions. Only the public-study
collection is searched; project/private collections are excluded. Old unmarked
references cannot consume the new study-candidate retrieval budget.

Without a matching passage, the existing native generation/error behavior
continues. The model checkpoint and provider routing remain unchanged. Existing
adapter construction remains compatible: source-library use is an optional
keyword, enabled at the two existing assistant entry points.

This updates shared reference knowledge. It does **not** teach the neural model
to answer arbitrary questions, train weights, validate every source statement,
or implement autonomous code/weight promotion. The master's training approval
requirements remain in effect. The earlier native-training defects still need
repair before a training experiment.

## Live collection and checks

A bounded foreground pass reused `PublicStudyAgent` to collect all four selected
pages into the existing `data/axen_learning.db` and `data/axen_knowledge.db`.
No second background worker was started. Each study was limited to one selected
source, four network requests, and the existing reader's byte/time/robots/access
limits; the whole pass had a 180-second deadline and resource checks. Existing
records were preserved.

All four reads completed. The pass's final process-tree RSS snapshot was about
406 MiB, with about 3,329 MiB system RAM available. These are snapshots, not
continuous peak-memory measurements. No neural model was loaded by collection.
The existing running AEXN worker was observed in LEARNING/idle state; it was not
stopped, restarted, or replaced.

Evidence:

- `outputs/curated-study-20261019/collection-report.json`: per-source results and resources.
- `outputs/curated-study-20261019/live-handoff.json`: actual cited excerpts retrieved from the saved library for four diagnostic queries.
- `outputs/curated-study-20261019/final-tests.xml`: **91 tests passed in 16.25 seconds** after repairs.
- `outputs/curated-study-20261019/verification.json`: checkpoint/index preservation and artifact hashes.

The focused suite includes the new handoff tests plus public/continuous research,
GitHub-only policy, Phase 3, RAG, native-chat, source-answering, and language
pipeline regressions. Tests use local fixtures and no training updates.
Compilation of modified Python modules also passed.

Two initial tests failed: private literal addresses were not rejected while
validating plans, and mixed-source jobs affected a legacy GitHub-only scheduler
test. Both were repaired before the final run. A live check also exposed old
references crowding out marked study pages; metadata filtering now happens before
candidate limits and has a dedicated regression test. The GitHub-only rejection
test was updated to assert the intentional change: invalid explicit URLs must
fail rather than authorize replacement repository searches.

## Exact source changes

| File | Change |
|---|---|
| `configs/autonomy.json` | Four explicit study jobs and the two new documentation domains. Existing research-only/activation settings preserved. |
| `axen/evolution/public_learning.py` | Reading-plan validation and prioritization; scoped reads; stable deduplication content; shared-reference metadata and lesson provenance. |
| `axen/evolution/learning_worker.py` | Validate configured reading plans during configuration loading. |
| `axen/evolution/learning_api.py` | Mark manual URL studies as explicit-source-only jobs. |
| `axen/knowledge/knowledge_manager.py` | Preserve ingestion metadata and expose optional study-only retrieval. |
| `axen/knowledge/document_chunker.py` | Preserve source metadata on normal and fallback chunks. |
| `axen/knowledge/knowledge_retriever.py` | Forward optional study filtering to the existing vector and lexical searches. |
| `axen/knowledge/vector_store.py` | Filter marked study references before vector/lexical candidate limits. No schema migration. |
| `app/ai/chat_adapter.py` | Optional public-study lookup, bounded cited excerpts, and reference-response provenance. |
| `app/ui/backend_service.py` | Enable shared-study lookup for the existing unified answering path, including programming explanation questions before the coding branch. Code-generation/edit requests retain their dispatch. |
| `axen/assistant/controller.py` | Enable the same lookup for the default native controller path. |
| `tests/test_curated_study_handoff.py` | End-to-end source sharing, deduplication, URL rejection, collection isolation, instruction isolation and candidate filtering. |
| `tests/test_github_only_learning.py` | Assert rejection rather than replacement searches for disallowed explicit URLs. |

The collector and test artifacts under `outputs/curated-study-20261019` are audit
and execution evidence, not a new training system. All changes are unstaged;
the preexisting Git index was preserved.

## Activate and limitations

Restart AEXN normally once and refresh its page to load the changed Python code
and reading configuration. The four initial references are already saved. Try:

```text
What does the PyTorch tutorial cover?
```

Look for “From my study library (source excerpt)” and the actual source link.
This explicitly distinguishes retrieved evidence from neural generation.

Only the selected landing pages/README were collected, not every course chapter,
repository file, or linked website. Scheduled jobs refresh these pages within
the existing worker's finite session/resource budgets; hourly scheduling is not
an unlimited always-on crawler. HTTPS redirects, blocked robots policies, byte
limits or unavailable networks can make future reads fail visibly.

Snippet selection uses lexical matching and can return introductory or partial
material instead of a complete answer. It does not prove semantic correctness
or general conversational capability. Changed source versions may coexist in
the library; timestamps and hashes preserve their provenance. Existing source
license signals are not blanket permission to include the pages in neural
training. No training dataset or source-license approval was created here.
