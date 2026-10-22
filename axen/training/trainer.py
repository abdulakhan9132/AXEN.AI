"""
axen/training/trainer.py
========================
Configurable PyTorch Training Engine for AEXN AI.

Features:
- AdamW Optimizer matching exact project specification:
  AdamW(lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
- Automatic GPU / CPU hardware selection
- Gradient accumulation and gradient clipping
- Mixed precision (torch.amp.autocast) when CUDA available
- Validation loss calculation and early stopping
- Checkpoint saving & resume support with optimizer state
- Separate output directories for experimental runs
"""

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import time
from typing import Optional, Dict, Any, Union, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from axen.model.transformer import AEXNTransformer

logger = logging.getLogger("AEXNTrainer")


import math

@dataclass
class TrainingConfig:
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    batch_size: int = 4
    grad_accum_steps: int = 4
    max_grad_norm: float = 1.0
    num_epochs: int = 3
    max_steps: Optional[int] = None
    warmup_steps: int = 20
    min_lr_ratio: float = 0.1
    lr_decay: str = "cosine"
    eval_interval: int = 50
    save_interval: int = 100
    early_stopping_patience: int = 20
    mixed_precision: bool = True
    max_kept_checkpoints: int = 3
    output_dir: str = "checkpoints/experiment_latest"


class AEXNTrainer:
    """Trainer for AEXNTransformer."""

    def __init__(
        self,
        model: AEXNTransformer,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        config: Optional[TrainingConfig] = None,
        device: Optional[torch.device] = None,
    ):
        self.config = config or TrainingConfig()
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.model = model.to(self.device)

        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=len(train_dataset) > self.config.batch_size,
        )

        if eval_dataset and len(eval_dataset) > 0:
            self.eval_loader = DataLoader(
                eval_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
            )
        else:
            self.eval_loader = None

        # Optimizer with 2 parameter groups to match historical checkpoint structure exactly:
        # Group 0: 2D weights (p.dim() >= 2) with weight decay
        # Group 1: 1D biases and layernorms (p.dim() < 2) without weight decay
        decay_params = [p for p in self.model.parameters() if p.requires_grad and p.dim() >= 2]
        nodecay_params = [p for p in self.model.parameters() if p.requires_grad and p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]

        self.optimizer = torch.optim.AdamW(
            optim_groups,
            lr=self.config.learning_rate,
            betas=(self.config.beta1, self.config.beta2),
            eps=self.config.eps,
            amsgrad=False,
        )

        # GradScaler for mixed precision
        self.use_amp = self.config.mixed_precision and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.global_step = 0
        self.epoch = 0
        self.best_eval_loss = float("inf")

        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def get_lr_factor(self, step: int, total_steps: int) -> float:
        """Compute learning rate scaling factor for warmup + decay."""
        warmup = max(1, self.config.warmup_steps)
        if step < warmup:
            return float(step + 1) / float(warmup)
        if self.config.lr_decay == "cosine":
            progress = float(step - warmup) / float(max(1, total_steps - warmup))
            progress = min(1.0, max(0.0, progress))
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.config.min_lr_ratio + (1.0 - self.config.min_lr_ratio) * cosine_decay
        elif self.config.lr_decay == "linear":
            progress = float(step - warmup) / float(max(1, total_steps - warmup))
            progress = min(1.0, max(0.0, progress))
            return self.config.min_lr_ratio + (1.0 - self.config.min_lr_ratio) * (1.0 - progress)
        return 1.0

    def train_step(self, batch) -> float:
        """Execute one forward and backward accumulation step.
        Returns:
            unscaled_loss: Average cross-entropy loss per valid token in this microbatch (float)
        """
        self.model.train()

        if len(batch) == 3:
            inputs, targets, attn_mask = batch
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            attn_mask = attn_mask.to(self.device)
        else:
            inputs, targets = batch
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            attn_mask = None

        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
            _, loss = self.model(inputs, targets=targets, attention_mask=attn_mask)
            # Backward gradient is scaled by grad_accum_steps so accumulated gradient
            # equals the average gradient across all microbatches in the effective batch.
            loss_scaled = loss / self.config.grad_accum_steps

        self.scaler.scale(loss_scaled).backward()
        return float(loss.item())

    def evaluate(self) -> float:
        """Run evaluation loop and return mean validation loss per valid target token."""
        if not self.eval_loader:
            return 0.0

        self.model.eval()
        total_loss_tokens = 0.0
        total_valid_tokens = 0

        with torch.no_grad():
            for batch in self.eval_loader:
                if len(batch) == 3:
                    inputs, targets, attn_mask = batch
                    inputs = inputs.to(self.device)
                    targets = targets.to(self.device)
                    attn_mask = attn_mask.to(self.device)
                else:
                    inputs, targets = batch
                    inputs = inputs.to(self.device)
                    targets = targets.to(self.device)
                    attn_mask = None

                valid_tokens = int((targets != -100).sum().item()) if targets is not None else inputs.numel()

                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                    _, loss = self.model(inputs, targets=targets, attention_mask=attn_mask)

                if loss is not None and valid_tokens > 0:
                    total_loss_tokens += loss.item() * valid_tokens
                    total_valid_tokens += valid_tokens

        return total_loss_tokens / max(1, total_valid_tokens)

    def save_checkpoint(self, filename: str = "checkpoint.pt", extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        """Save training checkpoint with model weights, optimizer, and metadata."""
        # Safety check: Never overwrite historical checkpoints
        protected_dirs = [
            Path("outputs/training/runs").resolve(),
            Path("outputs/training/runs/basic_english_followup_20261020_v1_conditional/block_02").resolve(),
        ]
        if any(self.output_dir.resolve() == p for p in protected_dirs):
            raise PermissionError(f"Refusing to save into protected historical directory: {self.output_dir}")

        dest = self.output_dir / filename
        data = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scaler_state": self.scaler.state_dict() if self.use_amp else None,
            "global_step": self.global_step,
            "epoch": self.epoch,
            "best_eval_loss": self.best_eval_loss,
            "config": self.config.__dict__,
            "meta": extra_meta or {},
        }
        torch.save(data, str(dest))

        # Safe checkpoint retention: rotate only periodic step checkpoints in active output_dir
        if filename.startswith("checkpoint_step_") and filename.endswith(".pt"):
            step_checkpoints = sorted(
                self.output_dir.glob("checkpoint_step_*.pt"),
                key=lambda p: p.stat().st_mtime
            )
            max_keep = getattr(self.config, "max_kept_checkpoints", 3)
            if len(step_checkpoints) > max_keep:
                for old_ckpt in step_checkpoints[:-max_keep]:
                    # Never delete best_model.pt, latest.pt, final.pt, or historical runs
                    if old_ckpt.name not in ("best_model.pt", "latest.pt", "final.pt"):
                        try:
                            old_ckpt.unlink()
                            logger.info("Rotated old periodic checkpoint: %s", old_ckpt.name)
                        except Exception:
                            pass

        return dest

    def load_checkpoint(self, path: Union[str, Path]) -> None:
        """Resume training from checkpoint with model weights, optimizer, and training metrics."""
        checkpoint = torch.load(str(path), map_location=self.device, weights_only=False)
        state_dict = checkpoint.get("model_state", checkpoint.get("state_dict", checkpoint))

        if any(k.startswith("transformer.") for k in state_dict.keys()):
            from axen.model.transformer import remap_checkpoint_keys
            state_dict = remap_checkpoint_keys(state_dict)

        self.model.load_state_dict(state_dict, strict=True)

        opt_state = checkpoint.get("optimizer_state", checkpoint.get("optimizer"))
        if opt_state is not None:
            try:
                self.optimizer.load_state_dict(opt_state)
            except Exception as e:
                logger.warning("Could not restore optimizer state: %s", e)

        scaler_st = checkpoint.get("scaler_state", checkpoint.get("scaler"))
        if scaler_st is not None and self.use_amp:
            try:
                self.scaler.load_state_dict(scaler_st)
            except Exception:
                pass

        meta = checkpoint.get("meta", {})
        self.already_completed_steps = meta.get("new_steps", 0) if isinstance(meta, dict) else 0
        self.initial_val_loss_saved = meta.get("initial_val_loss", None) if isinstance(meta, dict) else None
        if self.already_completed_steps > 0:
            self.best_eval_loss = checkpoint.get("best_eval_loss", float("inf"))
        else:
            self.best_eval_loss = float("inf")

        self.global_step = checkpoint.get("global_step", checkpoint.get("step", 0))
        self.epoch = checkpoint.get("epoch", 0)
        logger.info(
            "Resumed checkpoint from %s at global_step=%d, epoch=%d, best_loss=%.4f (prior new_steps: %d)",
            path,
            self.global_step,
            self.epoch,
            self.best_eval_loss,
            self.already_completed_steps,
        )

    def train(self, max_steps: Optional[int] = None) -> Dict[str, Any]:
        """Run training loop for exactly target_new_steps new optimizer updates."""
        target_new_steps = max_steps or self.config.max_steps or 100
        initial_global_step = self.global_step
        new_steps_completed = getattr(self, "already_completed_steps", 0)
        patience_counter = 0
        start_time = time.time()
        running_loss_tokens = 0.0
        running_valid_tokens = 0

        # Initial baseline evaluation before training starts
        initial_val_loss = getattr(self, "initial_val_loss_saved", None)
        if initial_val_loss is None:
            initial_val_loss = self.evaluate()
            self.initial_val_loss_saved = initial_val_loss

        if self.best_eval_loss == float("inf"):
            self.best_eval_loss = initial_val_loss

        print(f"--- RESUMED TRAINING START ---")
        print(f"Initial Global Step:     {initial_global_step}")
        print(f"Prior Run Updates Done:  {new_steps_completed}")
        print(f"Target Total Run Updates:{target_new_steps} updates")
        print(f"Initial Baseline Dev Loss:{initial_val_loss:.4f}")
        print(f"Output Directory:        {self.output_dir}")
        print("-" * 75)

        for epoch in range(self.config.num_epochs):
            self.epoch = epoch
            for step_in_epoch, batch in enumerate(self.train_loader):
                targets = batch[1] if len(batch) >= 2 else None
                batch_valid_tokens = int((targets != -100).sum().item()) if targets is not None else batch[0].numel()
                loss_val = self.train_step(batch)
                if not math.isfinite(loss_val):
                    raise ValueError(f"Encountered non-finite loss {loss_val} at step {self.global_step}")
                running_loss_tokens += loss_val * batch_valid_tokens
                running_valid_tokens += batch_valid_tokens

                # Optimizer step on accumulation boundaries
                if (step_in_epoch + 1) % self.config.grad_accum_steps == 0:
                    if self.config.max_grad_norm > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)

                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)

                    self.global_step += 1
                    new_steps_completed += 1

                    # Update learning rate schedule across new_steps_completed
                    lr_factor = self.get_lr_factor(new_steps_completed, target_new_steps)
                    current_lr = self.config.learning_rate * lr_factor
                    for group in self.optimizer.param_groups:
                        group["lr"] = current_lr

                    # Logging & Evaluation every eval_interval
                    if new_steps_completed % self.config.eval_interval == 0:
                        avg_train = running_loss_tokens / max(1, running_valid_tokens)
                        running_loss_tokens = 0.0
                        running_valid_tokens = 0
                        eval_loss = self.evaluate()

                        gpu_mem_str = "N/A"
                        if self.device.type == "cuda":
                            vram_used = torch.cuda.memory_allocated(self.device) / (1024**2)
                            vram_res = torch.cuda.memory_reserved(self.device) / (1024**2)
                            gpu_mem_str = f"{vram_used:.1f} MB (res: {vram_res:.1f} MB)"

                        try:
                            import psutil
                            disk_free_gb = psutil.disk_usage(str(self.output_dir.resolve())).free / (1024**3)
                            disk_str = f"{disk_free_gb:.2f} GB"
                            if disk_free_gb < 1.0:
                                raise RuntimeError(f"Critically low disk space ({disk_free_gb:.2f} GB)! Aborting safely.")
                        except Exception as e:
                            disk_str = "N/A"

                        if not math.isfinite(eval_loss):
                            raise ValueError(f"Non-finite validation loss {eval_loss} at step {self.global_step}")

                        elapsed = time.time() - start_time
                        print(
                            f"[Update {new_steps_completed:04d}/{target_new_steps} (Global: {self.global_step})] "
                            f"Train Loss: {avg_train:.4f} | Dev Loss: {eval_loss:.4f} | "
                            f"LR: {current_lr:.6f} | GPU VRAM: {gpu_mem_str} | Disk Free: {disk_str} | Elapsed: {elapsed:.1f}s",
                            flush=True,
                        )

                        if eval_loss < self.best_eval_loss:
                            self.best_eval_loss = eval_loss
                            patience_counter = 0
                            self.save_checkpoint("best_model.pt", {
                                "eval_loss": eval_loss,
                                "train_loss": avg_train,
                                "new_steps": new_steps_completed,
                                "lr": current_lr,
                            })
                        else:
                            patience_counter += 1

                        if patience_counter >= self.config.early_stopping_patience:
                            print(f"Early stopping triggered after {patience_counter} evals without improvement.")
                            break

                    if new_steps_completed % self.config.save_interval == 0:
                        self.save_checkpoint("latest.pt", {"new_steps": new_steps_completed})
                        self.save_checkpoint(f"checkpoint_step_{new_steps_completed}.pt", {"new_steps": new_steps_completed})
                    elif new_steps_completed in (250, 500, 1000):
                        self.save_checkpoint(f"checkpoint_step_{new_steps_completed}.pt", {"new_steps": new_steps_completed})

                    if new_steps_completed >= target_new_steps:
                        break

            if new_steps_completed >= target_new_steps:
                break

        # Final evaluation and checkpoint
        final_eval_loss = self.evaluate()
        final_path = self.save_checkpoint("final.pt", {
            "initial_val_loss": initial_val_loss,
            "final_eval_loss": final_eval_loss,
            "new_steps": new_steps_completed,
        })

        # Checkpoint-selection logic:
        # Consider final validation evaluation when selecting the lowest-loss checkpoint.
        # Never replace best_model.pt solely because a checkpoint is newer; only replace if strictly lower loss.
        if final_eval_loss < self.best_eval_loss:
            logger.info(
                "Final validation loss (%.4f) improves on periodic best (%.4f); updating best_model.pt",
                final_eval_loss,
                self.best_eval_loss,
            )
            self.best_eval_loss = final_eval_loss
            self.save_checkpoint("best_model.pt", {
                "eval_loss": final_eval_loss,
                "train_loss": avg_train if "avg_train" in locals() else None,
                "new_steps": new_steps_completed,
                "lr": current_lr if "current_lr" in locals() else self.config.learning_rate,
                "is_final": True,
            })

        duration = time.time() - start_time

        return {
            "initial_global_step": initial_global_step,
            "global_step": self.global_step,
            "new_steps_completed": new_steps_completed,
            "initial_val_loss": initial_val_loss,
            "final_val_loss": final_eval_loss,
            "best_eval_loss": self.best_eval_loss,
            "duration_seconds": duration,
            "final_checkpoint": str(final_path),
        }
