# AEXN AI

> Local-first AI assistant built in PyTorch and FastAPI, combining a custom 29.5M-parameter decoder-only Transformer, a capability router, local image diffusion, and a streaming web UI.

## Highlights

- **Decoder-Only Transformer from Scratch (PyTorch):** 29.5M parameters (`VOCAB_SIZE=4096`, `CONTEXT_LENGTH=256`, `NUM_LAYERS=8`, `NUM_HEADS=8`, `EMBED_DIM=512`, `FFN_DIM=2048`) with a custom BPE tokenizer (`data/tokenizer/aexn_bpe_v2_4096.json`) and custom training/evaluation pipeline (`axen/model/`, `axen/training/`).
- **Unified Capability Router (`axen/core/router.py`):** Routes user requests across native neural inference, safe AST arithmetic, local image diffusion (memory-optimized for 4 GB VRAM), project inspection, document reading, and web research.
- **Controlled Self-Improvement Loop (`axen/agent/self_improvement.py`):** Enforces a gated `PLAN -> INSPECT -> PROPOSE -> STAGE -> VERIFY -> REPORT` workflow with mandatory human authorization before applying changes.
- **Streaming Web Interface (`app/ui/`):** FastAPI + Server-Sent Events (SSE) token streaming with Markdown rendering, KaTeX math typesetting, and code panels.

## Verification & Benchmarks

- **Agent Routing Benchmark (`evaluation/benchmark_results.json`):** Evaluated 6 task categories (conversational, arithmetic, symbolic math, file search, chained multi-step, and bounded error recovery) across `fast`, `balanced`, and `deep` modes:
  - `fast`: 100% task completion, 100% verification pass rate, 326.3 ms avg latency
  - `balanced`: 100% task completion, 100% verification pass rate, 161.1 ms avg latency
  - `deep`: 100% task completion, 100% verification pass rate, 201.6 ms avg latency
- **Dataset Curation Audit (`AEXN_Extended_English_Report.md`):** Phase 2 English continuation prepared over a 22,615-window permutation; in the prepared `[3200:8000]` segment (4,800 windows), 372 genuine two-speaker dialogue windows were isolated without replacement — a 7.75% share of that segment — rather than relying on noisy source labels. Preparation only; that training run had not started in the report.

## Quick Start

### 1. Install dependencies

```bash
git clone https://github.com/abdulakhan9132/AXEN.AI.git
cd AXEN.AI
python -m venv .venv
```

Activate the virtual environment and install packages:

```bash
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

```powershell
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Launch the application

```bash
uvicorn app.ui.app:app --host 127.0.0.1 --port 8000
```

Or on Windows PowerShell:

```powershell
.\scripts\start.ps1
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

### 3. Run verification and tests

```bash
python scripts/verify_aexn.py
pytest tests -q
```

## Core Architecture

```text
AXEN.AI/
├── main.py
├── app/ui/                 # FastAPI server, SSE streaming UI, KaTeX + Markdown frontend
├── axen/
│   ├── core/               # engine.py, router.py
│   ├── model/              # transformer.py, tokenizer.py, generation.py
│   ├── training/           # dataset.py, trainer.py, evaluate.py
│   ├── agent/              # controller.py, self_improvement.py
│   ├── tools/              # registry.py, calculator.py, coding.py, web.py, documents.py
│   └── image/              # adapter.py (4 GB VRAM diffusion)
├── data/tokenizer/         # aexn_bpe_v2_4096.json
├── evaluation/             # benchmark_results.json and training evaluation logs
├── scripts/                # start.ps1, train.py, verify_aexn.py
└── tests/                  # test_model.py, test_training.py, test_tools.py, test_api.py
```
