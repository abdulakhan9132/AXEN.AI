$ErrorActionPreference = "Stop"

Set-Location "C:\Users\HN089WS\OneDrive\Desktop\AEXN AI"

$python = ".\.venv\Scripts\python.exe"
$outDir = "checkpoints/native_modern_pretrain_run01"

Write-Host "==========================================================================="
Write-Host "AEXN AI - 500-UPDATE NATIVE MODERN ENGLISH PRETRAINING RUNNER"
Write-Host "==========================================================================="

Write-Host ""
Write-Host "[1/4] Running Protected Asset Integrity Verification..."
& $python scripts\verify_rebuild_assets.py
if ($LASTEXITCODE -ne 0) { throw "Asset verification failed" }

Write-Host ""
Write-Host "[2/4] Running Complete Training Preflight..."
& $python scripts\preflight_native_training.py
if ($LASTEXITCODE -ne 0) { throw "Training preflight failed" }

$resumeCkpt = "outputs/training/runs/basic_english_followup_20261020_v1_conditional/block_02/best_model.pt"
if (Test-Path "$outDir\final.pt") {
    $resumeCkpt = "$outDir\final.pt"
    Write-Host ""
    Write-Host "Resuming previous run from: $resumeCkpt"
} elseif (Test-Path "$outDir\latest.pt") {
    $resumeCkpt = "$outDir\latest.pt"
    Write-Host ""
    Write-Host "Resuming previous run from: $resumeCkpt"
} else {
    Write-Host ""
    Write-Host "Starting fresh run resuming historical checkpoint: $resumeCkpt"
}

Write-Host ""
Write-Host "[3/4] Launching GPU Pretraining: 500 Updates on RTX 3050..."
& $python scripts\train.py --mode pretrain --data data/training/causal_modern_v1/train_causal_chunks.jsonl --val-data data/training/causal_modern_v1/val_causal_chunks.jsonl --resume $resumeCkpt --batch-size 4 --grad-accum 4 --lr 0.0001 --warmup-steps 50 --max-steps 500 --eval-interval 50 --save-interval 100 --output-dir $outDir

if ($LASTEXITCODE -ne 0) {
    throw "Training failed. Diagnostic logs preserved in $outDir."
}

Write-Host ""
Write-Host "[4/4] Verifying Protected Asset Integrity Post-Training..."
& $python scripts\verify_rebuild_assets.py
if ($LASTEXITCODE -ne 0) {
    throw "Protected asset integrity failed after training!"
}

Write-Host ""
Write-Host "==========================================================================="
Write-Host "500-UPDATE PRETRAINING COMPLETE SUCCESSFULLY"
Write-Host "==========================================================================="
