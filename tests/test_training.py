"""
tests/test_training.py
======================
Tests for AEXN training engine, dataset masking, and AdamW optimizer.
"""

import os
from pathlib import Path
import pytest
import torch
from axen.model.transformer import AEXNTransformer
from axen.model.tokenizer import AEXNTokenizer
from axen.training.dataset import DialogueSFTDataset, split_train_dev
from axen.training.trainer import AEXNTrainer, TrainingConfig
from axen.training.evaluate import calculate_perplexity, calculate_repetition_rate


def test_dialogue_sft_dataset_masking():
    """Verify that prompt tokens are masked with -100 while response tokens are supervised."""
    tok = AEXNTokenizer()
    records = [{"prompt": "Hello", "response": "Hello world!"}]
    ds = DialogueSFTDataset(records, tok, max_seq_len=32)

    assert len(ds) == 1
    input_ids, target_ids, attn_mask = ds[0]

    # Target should contain -100 for prompt tokens
    assert -100 in target_ids.tolist()
    # Target should also contain supervised response tokens
    supervised = [t for t in target_ids.tolist() if t != -100]
    assert len(supervised) > 0
    # Last supervised token must be EOS_ID
    assert supervised[-1] == tok.eos_token_id


def test_split_train_dev():
    """Verify deterministic dataset splitting."""
    data = list(range(100))
    train, dev = split_train_dev(data, dev_ratio=0.2, seed=42)
    assert len(train) == 80
    assert len(dev) == 20
    assert set(train).isdisjoint(set(dev))


def test_trainer_adamw_and_step(tmp_path):
    """Verify AdamW optimizer configuration and training step."""
    tok = AEXNTokenizer()
    records = [
        {"prompt": "What is 2 + 3?", "response": "5"},
        {"prompt": "Hello", "response": "Hi there"},
    ]
    ds = DialogueSFTDataset(records, tok, max_seq_len=32)
    model = AEXNTransformer(context_length=32, num_layers=2)

    cfg = TrainingConfig(
        learning_rate=0.001,
        weight_decay=0.01,
        beta1=0.9,
        beta2=0.999,
        batch_size=2,
        grad_accum_steps=1,
        output_dir=str(tmp_path),
    )
    trainer = AEXNTrainer(model, ds, ds, config=cfg)

    # Check optimizer parameters strictly
    pg = trainer.optimizer.param_groups[0]
    assert pg["lr"] == 0.001
    assert pg["weight_decay"] == 0.01
    assert pg["betas"] == (0.9, 0.999)

    # Execute 1 training step
    batch = next(iter(trainer.train_loader))
    loss = trainer.train_step(batch)
    assert isinstance(loss, float)
    assert loss > 0

    # Save and reload checkpoint
    ckpt = trainer.save_checkpoint("step1.pt")
    assert ckpt.exists()

    model2 = AEXNTransformer(context_length=32, num_layers=2)
    trainer2 = AEXNTrainer(model2, ds, config=cfg)
    trainer2.load_checkpoint(ckpt)

    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.allclose(p1, p2)


def test_metrics():
    """Verify perplexity and repetition rate calculations."""
    assert calculate_perplexity(0.0) == 1.0
    assert 2.71 < calculate_perplexity(1.0) < 2.72

    # Completely repetitive text
    rep_text = "word word word word word word"
    assert calculate_repetition_rate(rep_text) > 0.5

    # Diverse text
    div_text = "The quick brown fox jumps over the lazy sleeping dog"
    assert calculate_repetition_rate(div_text) == 0.0


def test_curriculum_config_schema():
    """Verify configs/native_english_curriculum.json contains valid Stage A and Stage B definitions."""
    import json
    cfg_path = Path("configs/native_english_curriculum.json")
    assert cfg_path.exists(), f"Configuration file missing: {cfg_path}"

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    assert "stages" in cfg
    assert "stage_a" in cfg["stages"]
    assert "stage_b" in cfg["stages"]

    stage_a = cfg["stages"]["stage_a"]
    assert stage_a["mode"] == "pretrain"
    assert Path(stage_a["source_train_data"]).exists()
    assert Path(stage_a["source_val_data"]).exists()
    assert Path(stage_a["starting_checkpoint"]).exists()
    assert stage_a["context_length"] == 256 if "context_length" in stage_a else cfg["context_length"] == 256

    stage_b = cfg["stages"]["stage_b"]
    assert stage_b["mode"] == "sft"
    assert Path(stage_b["source_train_data"]).exists()
    assert Path(stage_b["source_val_data"]).exists()
    assert Path(cfg["tokenizer_path"]).exists()


def test_versioned_causal_modern_v2_manifest():
    """Verify data/training/causal_modern_v2/manifest.json contains valid counts and zero leakage."""
    import json
    manifest_p = Path("data/training/causal_modern_v2/manifest.json")
    assert manifest_p.exists(), f"Versioned manifest missing: {manifest_p}"

    with open(manifest_p, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["version"] == "causal_modern_v2"
    metrics = manifest["metrics"]
    assert metrics["total_tokens"] > 5_118_720, "Corpus should exceed causal_modern_v1"
    assert metrics["unique_tokens_covered"] >= 3500
    assert metrics["test_leakage_detected"] == 0
    assert metrics["clean_documents_retained"] > 10000


def test_checkpoint_selection_final_eval(tmp_path):
    """Verify that final evaluation updates best_model.pt if it achieves strictly lower loss."""
    tok = AEXNTokenizer()
    records = [
        {"prompt": "Hello", "response": "Hello world!"},
        {"prompt": "Test", "response": "Test response"},
    ]
    ds = DialogueSFTDataset(records, tok, max_seq_len=32)
    model = AEXNTransformer(context_length=32, num_layers=2)

    out_dir = tmp_path / "ckpt_test"
    cfg = TrainingConfig(
        learning_rate=0.001,
        batch_size=2,
        grad_accum_steps=1,
        max_steps=2,
        eval_interval=100,  # Periodic eval won't fire during 2 steps
        save_interval=100,
        output_dir=str(out_dir),
    )

    trainer = AEXNTrainer(model=model, train_dataset=ds, eval_dataset=ds, config=cfg)
    # Set an artificially high baseline best_eval_loss
    trainer.best_eval_loss = 99.0
    results = trainer.train(max_steps=2)

    best_ckpt_p = out_dir / "best_model.pt"
    assert best_ckpt_p.exists(), "best_model.pt must be saved if final eval improves best_eval_loss"
    loaded = torch.load(str(best_ckpt_p), map_location="cpu", weights_only=False)
    assert loaded["best_eval_loss"] < 99.0


def test_train_runner_overwrite_guard(tmp_path):
    """Verify that train.py refuses to overwrite an existing directory containing checkpoints unless authorized."""
    import subprocess
    import sys

    ckpt_dir = tmp_path / "protected_run"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "final.pt").write_text("dummy checkpoint")

    cmd = [
        sys.executable,
        "scripts/train.py",
        "--output-dir", str(ckpt_dir),
        "--max-steps", "1",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode != 0
    assert "Refusing to overwrite completed experiment directory" in (res.stderr + res.stdout)
