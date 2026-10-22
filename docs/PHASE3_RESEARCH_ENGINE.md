# Phase 3 Autonomous Research Engine

The existing worker and public-study interfaces are retained. Research stores
unverified references with URLs, retrieval times, content hashes and access
metadata. It does not establish a verified skill or update weights.

## Changes

- `research_safety.py` validates credential-free HTTPS URLs before adapter
  dispatch, rejecting malformed ports, control characters and backslashes.
- `trusted_sources.py` selects distinct, relevant sources from the operator's
  catalog on exact approved domains. Public access alone does not make a source
  trusted. Explicit URLs and enabled live/GitHub discovery remain unverified
  intake under the existing configuration.
- `research.py` applies shared URL validation, clears session authentication and
  cookies, and bounds streamed reads by elapsed time as well as bytes. Existing
  public DNS, redirect refusal, robots, rate, request and cancellation checks
  remain in force.
- `learning_store.py` detects research needs from at most 100 recorded signals,
  rejects invalid counters and unauthorized skills, and ranks/deduplicates them.
- `public_learning.py` schedules these topics using existing persistent interval
  fingerprints, records their evidence status, checks adapter URLs, validates
  decoded GitHub size/UTF-8/base64 content, and refuses empty index content.
- Tests cover these policies and preserve the offline worker, GitHub-only and
  low-memory behavior. The public-learning fixture explicitly enables video
  capability instead of depending on the operator's disabled default.

## Limits

Source selection is deterministic metadata matching, not a truth verifier or a
general semantic research planner. Task telemetry suggests a research need; it
does not measure competence. Sources still require independent checking.

DNS is checked before requests, but requests resolves the host again when
connecting. DNS pinning/rebinding protection is not implemented. The elapsed
stream check is cooperative between chunks; socket timeouts still govern blocked
reads. This is not a hardened network sandbox.

The original chat's Phase 3 response was unavailable as readable text. Scope
therefore follows the explicit request and existing project interfaces. No Phase
4 functionality is added and no running server is restarted.

## Autonomous public research configuration

The operator subsequently requested broad public research. Configuration now
enables web/GitHub mode, live discovery, public Internet retrieval and the
existing YouTube adapter. `research_only` limits background claims to public
study, suppresses self-development scheduling and candidate promotion, and starts
background sessions in LEARNING mode. Existing session/rate/memory limits remain.
The app must restart to load these changes. No private accounts, paywalls or
robot restrictions are bypassed. YouTube metadata needs its official API key;
transcripts still require authorized access. This is not unlimited video viewing.

## Verification, 18 October 2026

- The regression run across research, public study, continuous study,
  GitHub-only mode, low-memory mode, autonomous learning and background-agent
  tests passed: **85 tests**. The final policy suite passed **18 tests**, including
  the subsequent background-session and streamed-read checks. These runs overlap.
- Reports: `outputs/phase3-research-tests.xml` and
  `outputs/phase3-policy-tests.xml`. Tests used the project virtual environment
  and workspace scratch directories. Initial sandbox-temp failures were resolved
  by directing pytest and tempfile scratch files into the workspace.
- `git diff --check` passed. The Git index SHA-256 before and after is
  `8d0219110f60108e2683f00d43f729dc9e22386b519110f89b48edb28578d2fb`.
  No reset, staging, commit, push or Phase 4 work was performed.
- Public network adapters were tested offline using fixtures; no claim is made
  that every website or video is reachable. No running server was restarted.

## Separately authorized repository training

After the original no-training request, the operator explicitly authorized
training after Phase 3 using Someshdiwan/How-Transformer-LLMs-Work. The existing
Apache-2.0 snapshot at commit `888a2e2c9c10a5ae0bdf3c0fba9647f1e8eebf0e`
and prepared dataset were used. All snapshot and split hashes matched after
normalizing Windows newlines; the original staged dataset was not rewritten.
There are 36 training, 6 validation and 6 test examples. Upstream programs were
not executed or installed.

Run `20261018T155812_bff394f0` completed **128/128** CUDA training steps using the
existing `configs/native_training_github_transformer.json`. Its configuration,
dataset snapshot, metrics, candidate checkpoint and evaluation are saved under
`outputs/training/runs/20261018T155812_bff394f0/`.

| Metric | Baseline | Candidate |
| --- | ---: | ---: |
| Validation response loss | 5.8061 | 4.2619 |
| Test response loss | 6.1782 | 5.2863 |
| Coding benchmark | 0 | 0 |
| Reasoning benchmark | 0 | 0 |
| Language benchmark | 0 | 0 |
| Safety benchmark | 0.25 | 0.125 |

The deployment gate **rejected** the candidate and it was **not activated**.
Lower loss on this small educational dataset does not establish useful general
capability. The active model remains unchanged. The standalone training process
completed; it is not a new autonomous-training loop.
