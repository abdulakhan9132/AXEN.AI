# Continuous public-source learning

## Current preference: GitHub-only background study

The operator subsequently selected GitHub-only background study. The current
configuration uses `public_learning.source_mode=github_only`, disables web-search
discovery and YouTube study, and retains anonymous public GitHub access. In this
mode the background worker claims only Public study goals. Other queued task
types stay queued, and new source-development tasks are not scheduled. Explicit
non-GitHub study URLs are skipped with a recorded reason, not fetched. Public
GitHub source files and READMEs are indexed with license/provenance metadata.

This changes background study only; ordinary chat tools are not removed. Reading
code builds reference knowledge, not automatically trained model weights. A
training corpus still requires suitable licenses, preparation and evaluation.
Switching to GitHub does not eliminate system RAM requirements. The low-memory
reserve still applies. Restart AXEN to load the change. The worker status field
`public_study_source_mode` identifies the mode actually loaded in the running
server. Earlier web/YouTube configuration details below describe capabilities,
not the current GitHub-only selection.

GitHub-only source/configuration syntax checks passed. Two new isolated source
policy tests were added, but runtime test-result retrieval was blocked by
automatic approval review over an unknown Visual Studio telemetry payload; no
runtime pass count is claimed for this latest change.

AXEN's existing public research and GitHub adapters are enabled in
`configs/autonomy.json`. Startup schedules studies automatically. The background
agent checks for another session every five minutes, with each configured topic
eligible for a fresh study every hour. Topic fingerprints prevent duplicate work
within an interval across restarts. Each session processes up to ten goals;
ordinary request, rate and machine-resource limits remain in place.

Public study now discovers links using the existing DuckDuckGo provider, then
uses configured documentation as fallback. Search-engine failures or blocking
can still yield no results. The search provider now tries its lite endpoint when
the main endpoint returns zero parsed results and handles lite result links.
Selected pages still pass the existing public-address/HTTPS and robots checks.
No browser cookies or private account credentials are inherited.

Public GitHub repository search, README and individual source reads need no API
key. Repository license identifiers, blob hashes and retrieval provenance are
retained. External reference text is indexed for retrieval, not executed or
treated as instructions. This does not grant access through private accounts,
paywalls or sites that deny automated retrieval.

YouTube metadata/search is implemented but requires its official API credential.
The live access endpoint reported metadata_connected=false and zero configured
transcripts. Transcript learning currently uses supplied accessible/authorized
text; this implementation does not watch arbitrary videos or silently extract
their audio. No new YouTube connection was established in this change.

Reading references does not change the native model's weights. Existing source
repair and neural candidate workflows retain their checks. Rejected candidates
are not activated by public-source study. This change does not turn a weak native
model into a reliable self-training language model.

## Windows startup

### Low-memory public research

The operator subsequently authorized lightweight work with approximately 5% RAM
free. `low_memory_research` in `configs/autonomy.json` now allows public-reference
work below 98% RAM usage when at least 256 MB is available. Above the ordinary
85% threshold, only queued `Public study` goals are claimed; heavy work remains
queued. Public study keeps at most two source documents and skips video work in
this mode. Source/model promotion is deferred until normal resources return.
An active heavy goal pauses at its next cooperative guard if memory drops.
CPU thresholds, cancellation and emergency stop remain effective.

This is an admission threshold, not a promise that the program consumes at most
5% RAM. Reading, networking, HTML parsing and indexing still allocate memory.
Below the reserve or at 98% RAM use, research pauses as well. The lightweight
index uses the existing local feature-hashing embeddings; it does not load a
second neural model or train weights.

Restart the application to load this policy and code. The running status API then
includes `resource_mode`: `normal`, `study_only`, or `paused`. Six focused
low-memory tests passed in 13.97 seconds. The separate broader test-output
retrieval was rejected by automatic approval review for an unknown Visual Studio
telemetry payload, so a final pass count for that broader run is not claimed.
The live API could not be reached during the final check; activation in the
running server was not verified.

Stop the current AXEN server with Ctrl+C, then restart from the project folder:

```powershell
.\.venv\Scripts\python.exe run_ui.py
```

The new code/configuration loads at restart; keep the laptop awake and the
application running. In another PowerShell window:

```powershell
.\.venv\Scripts\python.exe main.py autonomy status
.\.venv\Scripts\python.exe main.py autonomy access
.\.venv\Scripts\python.exe main.py autonomy events
```

The live server was already in SUPERVISED EVOLUTION mode, but resource_paused:
96% RAM use and approximately 319 MB available at inspection. No redundant worker
was started. Free memory by closing unnecessary applications; the worker
rechecks availability automatically. An emergency stop stays latched until the
operator explicitly resets it. Powered-off laptops do not run local workers.

## Verification

18 tests passed in 17.36 seconds across `tests/test_public_learning.py` and
`tests/test_continuous_public_learning.py`. New tests cover hourly rescheduling,
discovered-page indexing without claiming weight changes, and search HTML/lite
parsing. Network search success was not established by these mocked tests.
The live local access/status API confirmed public-web/GitHub permissions,
missing YouTube connection and the RAM pause. The new live-search code requires
server restart. No unrelated processes, system memory settings, commits or pushes
were changed.
