# AXEN offline LLM teacher lessons v1

The assisting ChatGPT/Codex LLM authored the 72 literal question/answer pairs in
`scripts/train_teacher_lessons.py` during the user's request to train with an LLM.
This is supervised imitation of teacher responses, not teacher-logit distillation,
an API integration, or training the teacher itself. Exact teacher backend/model
identifier is unavailable. No API key or external model is needed for this run.

There are 54 training, 9 validation and 9 test examples. All three paraphrases of
each intent/problem/function stay in one split. Answers cover short conversation,
creator attribution, truthful operational limits, English, arithmetic and Python.
The existing 32-case broad benchmark is unchanged and excluded from optimization.
No claim is made that benchmark topics are semantically independent of the lessons
or the base checkpoint's earlier training.

Arithmetic answers are checked computationally. Five literal Python functions are
parsed and tested on ten fixed input/output cases in `tests/test_teacher_lessons.py`.
Other answers have teacher self-review only, not independent human verification.
Generated candidate code is never executed by the evaluator. These checks do not
prove the quality of an arbitrary imported teacher dataset.

The training command creates a separate candidate using the earlier balanced-run
checkpoint as initial weights. It never promotes a checkpoint or changes providers.
The model remains the existing approximately 1.33M-parameter, 64-token-context AXEN
Transformer. This small curriculum cannot transfer a large teacher's full skills.

From the AXEN project directory in Windows PowerShell:

```powershell
# Rebuild/check the exact version without training:
.\.venv\Scripts\python.exe scripts/train_teacher_lessons.py --prepare-only

# Optional repeat experiment; creates a NEW run, not a continuation:
.\.venv\Scripts\python.exe scripts/train_teacher_lessons.py --steps 1500 --device cpu

# Inspect the actual run created in this session:
.\.venv\Scripts\python.exe main.py training status 20261015T163838_943db907
```

The script's base checkpoint is local to this repository and must exist. Refer to
the per-run `run.json`, `report.json`, `teacher_summary.json` and frozen dataset
for actual provenance, results and hashes. Training approval is based on the
user's explicit instruction; model deployment requires separate review.

The initial auto/CUDA attempt `20261015T163748_b0222706` failed with a CUDA
out-of-memory exception. The CPU run above is a fresh candidate with the same
initial weights and lessons, not a resumed CUDA optimizer state.
