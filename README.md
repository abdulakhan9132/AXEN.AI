# AEXN AI

**Created by Abdullah Khan Suri**

A clean, modular, and local-first AI system built from scratch in PyTorch and FastAPI, featuring:
- **Native Decoder-Only Transformer**: 29.5M parameters (`VOCAB_SIZE=4096`, `CONTEXT_LENGTH=256`, `NUM_LAYERS=8`, `NUM_HEADS=8`, `EMBED_DIM=512`, `FFN_DIM=2048`).
- **Unified Engine & Capability Router**: Single central assistant routing between native neural inference, safe AST arithmetic, local image diffusion, project inspection, document reading, and web research.
- **Preserved Modern UI**: Rich, interactive web interface with streaming SSE token generation, markdown rendering, KaTeX math typesetting, and code panels.
- **Local Image Generation**: Integrated diffusion pipeline with memory optimizations for 4GB VRAM.
- **Level 2 Controlled Self-Improvement**: Enforces `PLAN → INSPECT → PROPOSE → STAGE → VERIFY → REPORT` with mandatory human authorization.

---

## Directory Structure

```
AEXN AI/
├── main.py
├── app/
│   └── ui/
│       ├── app.py
│       ├── templates/
│       │   └── index.html
│       └── static/
│           ├── css/
│           └── js/
├── axen/
│   ├── core/
│   │   ├── engine.py
│   │   └── router.py
│   ├── model/
│   │   ├── transformer.py
│   │   ├── tokenizer.py
│   │   └── generation.py
│   ├── training/
│   │   ├── dataset.py
│   │   ├── trainer.py
│   │   └── evaluate.py
│   ├── agent/
│   │   ├── controller.py
│   │   └── self_improvement.py
│   ├── tools/
│   │   ├── registry.py
│   │   ├── calculator.py
│   │   ├── coding.py
│   │   ├── web.py
│   │   └── documents.py
│   └── image/
│       └── adapter.py
├── data/
│   ├── tokenizer/
│   │   └── aexn_bpe_v2_4096.json
│   └── training/
├── checkpoints/
├── configs/
├── scripts/
│   ├── start.ps1
│   ├── train.py
│   └── verify_aexn.py
├── tests/
│   ├── test_model.py
│   ├── test_training.py
│   ├── test_tools.py
│   └── test_api.py
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Launch the Application
Run the startup script:
```powershell
.\scripts\start.ps1
```
Or with Python:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.ui.app:app --host 127.0.0.1 --port 8000
```
Open [http://127.0.0.1:8000](http://127.0.0.1:8000/) in your browser.

### 2. Run Verification
```powershell
.\.venv\Scripts\python.exe scripts\verify_aexn.py
```

### 3. Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```
