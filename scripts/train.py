"""
scripts/train.py
================
CLI Training Runner for Native AEXN Transformer.
Created for AEXN AI.

Supports:
- Resumable training from existing or historical checkpoints
- Conversational SFT with assistant-only loss masking and complete EOS supervision
- Continuous causal text pretraining (sliding window next-token prediction)
- GPU utilization (CUDA + fp16 mixed precision) on RTX 3050 (4GB VRAM)
- Proper train/development split and validation loss tracking
- Separate experimental checkpoint directories
"""

import argparse
import json
import logging
import os
from pathlib import Path
import sys
from typing import List, Dict

# Ensure project root in sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ensure robust UTF-8 printing on Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")

import torch
from axen.model.transformer import AEXNTransformer
from axen.model.tokenizer import AEXNTokenizer
from axen.training.dataset import (
    DialogueSFTDataset,
    CausalTextDataset,
    load_records_from_file,
    split_train_dev,
)
from axen.training.trainer import AEXNTrainer, TrainingConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("AEXNTrainCLI")


DEFAULT_TRAIN_DATA = "data/training/train.jsonl"
DEFAULT_VAL_DATA = "data/training/validation/val.jsonl"
DEFAULT_PRETRAIN_DATA = "data/training/causal_modern_v2/train_causal_chunks.jsonl"
DEFAULT_PRETRAIN_VAL = "data/training/causal_modern_v2/val_causal_chunks.jsonl"


def main():
    parser = argparse.ArgumentParser(
        description="AEXN Native Transformer Training Runner (GPU-accelerated, Resumable)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None, help="Path to training curriculum configuration (.json)")
    parser.add_argument("--stage", type=str, choices=["stage_a", "stage_b"], default=None, help="Stage definition from configuration ('stage_a' or 'stage_b')")
    parser.add_argument("--data", type=str, default=None, help="Path to training dataset (.jsonl, .bin, or .txt)")
    parser.add_argument("--val-data", type=str, default=None, help="Path to validation dataset (.jsonl, .bin, or .txt)")
    parser.add_argument("--mode", type=str, choices=["sft", "pretrain"], default=None, help="Training mode: 'sft' (dialogue) or 'pretrain' (causal text)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume weights and optimizer from")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for new checkpoints")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (AdamW)")
    parser.add_argument("--warmup-steps", type=int, default=None, help="Warmup steps for learning rate schedule")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size per forward step")
    parser.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps (effective batch = batch * grad_accum)")
    parser.add_argument("--max-steps", type=int, default=None, help="Maximum optimizer updates")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--eval-interval", type=int, default=None, help="Step interval for validation loss computation")
    parser.add_argument("--save-interval", type=int, default=None, help="Step interval for periodic checkpoint saving")
    parser.add_argument("--device", type=str, default=None, help="Explicit device (cuda or cpu)")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision (fp16) on CUDA")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly authorize overwriting an existing experiment output directory")
    args = parser.parse_args()

    # Load configuration file if provided
    config_data = {}
    stage_data = {}
    if args.config:
        cfg_p = Path(args.config)
        if not cfg_p.exists():
            raise FileNotFoundError(f"Curriculum configuration not found: {cfg_p}")
        with open(cfg_p, "r", encoding="utf-8") as f:
            config_data = json.load(f)
        stages = config_data.get("stages", {})
        if args.stage:
            if args.stage not in stages:
                raise ValueError(f"Stage '{args.stage}' not found in configuration. Available: {list(stages.keys())}")
            stage_data = stages[args.stage]
            print(f"Loaded configuration for {stage_data.get('name', args.stage)}: {stage_data.get('description', '')}")

    # Resolve parameters with precedence: explicit CLI arg > stage config > curriculum config > default
    mode = args.mode or stage_data.get("mode") or "pretrain"
    train_data = args.data or stage_data.get("source_train_data") or (DEFAULT_PRETRAIN_DATA if mode == "pretrain" else DEFAULT_TRAIN_DATA)
    val_data = args.val_data or stage_data.get("source_val_data") or (DEFAULT_PRETRAIN_VAL if mode == "pretrain" else DEFAULT_VAL_DATA)
    resume = args.resume or stage_data.get("starting_checkpoint")
    output_dir = args.output_dir or stage_data.get("output_dir") or "checkpoints/run_experiment"
    lr = args.lr if args.lr is not None else stage_data.get("learning_rate", 0.0003)
    warmup_steps = args.warmup_steps if args.warmup_steps is not None else stage_data.get("warmup_steps", 20)
    batch_size = args.batch_size if args.batch_size is not None else stage_data.get("batch_size", 4)
    grad_accum = args.grad_accum if args.grad_accum is not None else stage_data.get("grad_accum_steps", 4)
    max_steps = args.max_steps if args.max_steps is not None else stage_data.get("max_steps", 50)
    eval_interval = args.eval_interval if args.eval_interval is not None else stage_data.get("eval_interval", 25)
    save_interval = args.save_interval if args.save_interval is not None else stage_data.get("save_interval", 50)
    patience = stage_data.get("early_stopping_patience", 20)

    # Reassign resolved values to args for downstream code
    args.mode = mode
    args.data = train_data
    args.val_data = val_data
    args.resume = resume
    args.output_dir = output_dir
    args.lr = lr
    args.warmup_steps = warmup_steps
    args.batch_size = batch_size
    args.grad_accum = grad_accum
    args.max_steps = max_steps
    args.eval_interval = eval_interval
    args.save_interval = save_interval
    args.early_stopping_patience = patience

    # Prevent accidental overwriting of completed experiment directories
    out_path = Path(output_dir)
    if out_path.exists():
        existing_checkpoints = list(out_path.glob("*.pt"))
        if existing_checkpoints and not getattr(args, "overwrite", False):
            raise FileExistsError(
                f"Refusing to overwrite completed experiment directory: '{output_dir}'.\n"
                f"It contains {len(existing_checkpoints)} checkpoint file(s) ({[f.name for f in existing_checkpoints[:3]]}).\n"
                f"To authorize overwriting this directory, explicitly pass --overwrite."
            )

    # Determine device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokens_per_step = args.batch_size * 256 * args.grad_accum
    total_planned_tokens = tokens_per_step * args.max_steps

    print("=" * 75)
    print("AEXN AI — NATIVE NEURAL TRANSFORMER TRAINING RUNNER")
    print("=" * 75)
    print(f"Device:               {device.type.upper()}")
    if device.type == "cuda":
        print(f"GPU Name:             {torch.cuda.get_device_name(0)}")
        print(f"CUDA Mixed Precision: {not args.no_amp}")
    print(f"Training Mode:        {args.mode.upper()}")
    print(f"Hyperparameters:      LR={args.lr}, Warmup={args.warmup_steps}, Batch={args.batch_size}, GradAccum={args.grad_accum}")
    print(f"Tokens Per Update:    {tokens_per_step:,} tokens (effective batch size: {args.batch_size * args.grad_accum} seqs x 256 ctx)")
    print(f"Planned Update Steps: {args.max_steps:,} updates -> {total_planned_tokens:,} tokens total")
    print(f"Train Dataset:        {args.data}")
    print(f"Validation Dataset:   {args.val_data}")
    print(f"Output Directory:     {args.output_dir}")
    print("=" * 75)

    # Initialize Tokenizer and Model
    tokenizer = AEXNTokenizer()
    model = AEXNTransformer(bias=True)
    print(f"Model architecture initialized: {model.get_num_params():,} parameters.")

    # Load and build datasets
    train_path = Path(args.data)
    val_path = Path(args.val_data) if args.val_data else None

    if args.mode == "sft":
        train_records = []
        if train_path.exists():
            train_records = load_records_from_file(train_path)
            print(f"Loaded {len(train_records)} records from {train_path}")
        else:
            print(f"Warning: Training file {train_path} not found. Using baseline fallback data.")
            train_records = [
                {"input": "Hello", "target": "Hello! I am AXEN, your local AI assistant."},
                {"input": "What is water?", "target": "Water is a chemical substance composed of hydrogen and oxygen (H2O)."},
                {"input": "What is RAM?", "target": "RAM stands for Random Access Memory, high-speed working storage for computers."},
                {"input": "What is Python?", "target": "Python is a versatile, high-level programming language."},
            ]

        # Validation dataset
        val_records = []
        if val_path and val_path.exists():
            val_records = load_records_from_file(val_path)
            print(f"Loaded {len(val_records)} validation records from {val_path}")
        else:
            train_records, val_records = split_train_dev(train_records, dev_ratio=0.15)
            print(f"Split data into {len(train_records)} train records and {len(val_records)} validation records.")

        train_dataset = DialogueSFTDataset(train_records, tokenizer)
        val_dataset = DialogueSFTDataset(val_records, tokenizer) if val_records else None

    else:
        # Pretraining mode (continuous causal text)
        if not train_path.exists():
            raise FileNotFoundError(f"Pretraining file not found: {train_path}")

        print(f"Loading causal text dataset from {train_path}...")
        train_dataset = CausalTextDataset(train_path, tokenizer=tokenizer)
        if val_path and val_path.exists():
            print(f"Loading causal validation dataset from {val_path}...")
            val_dataset = CausalTextDataset(val_path, tokenizer=tokenizer)
        else:
            train_dataset, val_dataset = split_train_dev(train_dataset, dev_ratio=0.05)

    print(f"Active Datasets: Train samples={len(train_dataset)}, Dev samples={len(val_dataset) if val_dataset else 0}")

    config = TrainingConfig(
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        num_epochs=args.epochs,
        max_steps=args.max_steps,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        early_stopping_patience=getattr(args, "early_stopping_patience", 20),
        mixed_precision=not args.no_amp,
        output_dir=args.output_dir,
    )

    trainer = AEXNTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        config=config,
        device=device,
    )

    # Resume if requested
    if args.resume:
        resume_p = Path(args.resume)
        if resume_p.exists():
            print(f"Resuming training from checkpoint: {resume_p}")
            trainer.load_checkpoint(resume_p)
        else:
            print(f"Warning: Resume checkpoint {resume_p} not found. Starting from scratch.")

    print(f"Ready to train. Target updates: {args.max_steps} steps.")
    print("=" * 75)
    print("Starting controlled training loop...")
    results = trainer.train(max_steps=args.max_steps)

    print("\n" + "=" * 75)
    print("TRAINING RUN COMPLETE")
    print("=" * 75)
    print(f"New Updates Completed  : {results['new_steps_completed']}")
    print(f"Total Global Step      : {results['global_step']}")
    print(f"Initial Dev Loss       : {results['initial_val_loss']:.4f}")
    print(f"Final Dev Loss         : {results['final_val_loss']:.4f}")
    print(f"Best Dev Loss          : {results['best_eval_loss']:.4f}")
    print(f"Duration               : {results['duration_seconds']:.2f} seconds")
    print(f"Saved Final Checkpoint : {results['final_checkpoint']}")
    print("=" * 75)


if __name__ == "__main__":
    main()

