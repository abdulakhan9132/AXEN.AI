# AXEN RTX 3050 candidate configuration

The user requested use of the available graphics card. The separate candidate
preset `configs/native_training_gpu.json` selects CUDA explicitly, FP16 supported
by the existing trainer, batch size one, gradient accumulation four and context
128. It continues the separate 3.48M-parameter candidate, not the live model.
Its 32-update budget is a small GPU experiment, not enough to promise improved
language ability. It does not deploy or approve a checkpoint.

The live hardware endpoint previously confirmed an RTX 3050 Laptop GPU with
approximately 3.3 GB free VRAM. On this request's resource check, system RAM was
97.1% used with only 229 MB available. That is below even the configured 256 MB
light-research reserve; GPU training was therefore not launched. CUDA still needs
system RAM and Windows commit capacity for Python, PyTorch, data, checkpoint
loading and the CUDA runtime. VRAM is not a replacement for those allocations.
No claim is made that this new preset has completed a CUDA run. Existing CUDA
training support was verified in earlier experiments, which also encountered
memory failures on this machine.

Close unnecessary applications first. The existing automatic neural-training
worker requires at least 1 GB available system RAM. For this manual candidate,
use that same minimum; it is not a guarantee against memory errors.

Then run from the AXEN project folder:

```powershell
.\.venv\Scripts\python.exe main.py training start --config configs/native_training_gpu.json --foreground
```

The command prints a new run ID, trains a separate candidate and evaluates it.
An unavailable CUDA device fails clearly; it does not disguise a CPU run. The
candidate must pass the existing evaluation gates and deployment review.
The live model already uses automatic CUDA selection when it is loaded.
Public-web reading, downloads and SQLite indexing remain CPU/RAM activities.
