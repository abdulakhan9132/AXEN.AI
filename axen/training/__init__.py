"""
axen.training package
=====================
Exports AEXNTrainer, TrainingConfig, CausalTextDataset, DialogueSFTDataset, and evaluation utilities.
"""

from axen.training.dataset import (
    CausalTextDataset,
    DialogueSFTDataset,
    split_train_dev,
)
from axen.training.trainer import AEXNTrainer, TrainingConfig
from axen.training.evaluate import (
    evaluate_model_comprehensive,
    calculate_perplexity,
    calculate_repetition_rate,
)

__all__ = [
    "CausalTextDataset",
    "DialogueSFTDataset",
    "split_train_dev",
    "AEXNTrainer",
    "TrainingConfig",
    "evaluate_model_comprehensive",
    "calculate_perplexity",
    "calculate_repetition_rate",
]
