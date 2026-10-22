"""
tests/test_native_data_integrity.py
===================================
Regression tests for AEXN native training data integrity.
Verifies:
- Causal token shift (target_ids = input_ids shifted by 1)
- Token IDs bounded within vocab size (0..4095)
- Loss masking excluding padding (-100 ignored by cross entropy)
- Train vs Validation separation (zero leakage)
- Role marker audit in causal pretraining corpus
- CausalTextDataset API compatibility
"""

import hashlib
import json
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F

from axen.model.transformer import AEXNTransformer, VOCAB_SIZE, CONTEXT_LENGTH
from axen.model.tokenizer import AEXNTokenizer
from axen.training.dataset import CausalTextDataset

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CHUNKS_PATH = ROOT / "data/training/causal_modern_v1/train_causal_chunks.jsonl"
VAL_CHUNKS_PATH = ROOT / "data/training/causal_modern_v1/val_causal_chunks.jsonl"


def test_causal_chunks_alignment():
    """Verify input_ids and target_ids are shifted by exactly one position."""
    assert TRAIN_CHUNKS_PATH.exists(), f"Corpus missing: {TRAIN_CHUNKS_PATH}"

    sample_count = 0
    with open(TRAIN_CHUNKS_PATH, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= 100:  # test first 100 windows
                break
            record = json.loads(line)
            inp = record["input_ids"]
            tgt = record["target_ids"]

            assert len(inp) == CONTEXT_LENGTH, f"Chunk {idx} input length {len(inp)} != {CONTEXT_LENGTH}"
            assert len(tgt) == CONTEXT_LENGTH, f"Chunk {idx} target length {len(tgt)} != {CONTEXT_LENGTH}"

            # Check 1-position shift: inp[1:] must match tgt[:-1]
            assert inp[1:] == tgt[:-1], f"Chunk {idx} is not shifted by exactly 1 position"

            # Check vocabulary bounds
            assert all(0 <= t < VOCAB_SIZE for t in inp), f"Chunk {idx} has input token out of vocab"
            assert all(0 <= t < VOCAB_SIZE or t == -100 for t in tgt), f"Chunk {idx} has target token out of vocab"
            sample_count += 1

    assert sample_count == 100


def test_train_val_separation():
    """Verify train and validation chunks have zero hash collisions."""
    assert TRAIN_CHUNKS_PATH.exists()
    assert VAL_CHUNKS_PATH.exists()

    val_hashes = set()
    with open(VAL_CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            h = hashlib.sha256(json.dumps(rec["input_ids"]).encode("utf-8")).hexdigest()
            val_hashes.add(h)

    collision_count = 0
    with open(TRAIN_CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            h = hashlib.sha256(json.dumps(rec["input_ids"]).encode("utf-8")).hexdigest()
            if h in val_hashes:
                collision_count += 1

    assert collision_count == 0, f"Found {collision_count} overlapping chunks between train and dev sets"


def test_causal_dataset_api():
    """Verify CausalTextDataset loader loads correct torch tensor shapes and types."""
    tok = AEXNTokenizer()
    ds = CausalTextDataset(TRAIN_CHUNKS_PATH, tokenizer=tok)
    assert len(ds) > 0

    inp, tgt = ds[0]
    assert isinstance(inp, torch.Tensor)
    assert isinstance(tgt, torch.Tensor)
    assert inp.shape == (CONTEXT_LENGTH,)
    assert tgt.shape == (CONTEXT_LENGTH,)
    assert inp.dtype == torch.long
    assert tgt.dtype == torch.long
    assert torch.equal(inp[1:], tgt[:-1])


def test_loss_masking_ignores_pad():
    """Verify that cross entropy loss strictly ignores -100 target positions."""
    model = AEXNTransformer(context_length=16, num_layers=1)
    model.eval()

    inputs = torch.randint(0, VOCAB_SIZE, (1, 8))
    # Targets where last 4 positions are masked out with -100
    targets = torch.randint(0, VOCAB_SIZE, (1, 8))
    targets[0, 4:] = -100

    _, loss = model(inputs, targets=targets)

    # Compute loss manually on unmasked positions only
    logits, _ = model(inputs)
    unmasked_loss = F.cross_entropy(logits[0, :4, :], targets[0, :4])

    assert abs(loss.item() - unmasked_loss.item()) < 1e-5


def test_no_role_marker_contamination_in_causal_corpus():
    """Verify causal pretraining corpus contains zero uppercase serving role markers."""
    tok = AEXNTokenizer()
    user_tokens = tok.encode("USER:")
    asst_tokens = tok.encode("ASSISTANT:")

    with open(TRAIN_CHUNKS_PATH, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= 200:
                break
            rec = json.loads(line)
            inp = rec["input_ids"]
            inp_str = " ".join(map(str, inp))
            user_str = " ".join(map(str, user_tokens))
            asst_str = " ".join(map(str, asst_tokens))
            assert user_str not in inp_str, f"Chunk {idx} contains 'USER:' role marker"
            assert asst_str not in inp_str, f"Chunk {idx} contains 'ASSISTANT:' role marker"


def test_causal_balanced_v4_integrity():
    """Verify newly generated causal_balanced_v4 dataset integrity and metrics."""
    manifest_p = ROOT / "data/training/causal_balanced_v4/manifest.json"
    assert manifest_p.exists(), f"v4 manifest missing: {manifest_p}"

    with open(manifest_p, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # 1. Token count checks (rebalanced curriculum: 41.8M tokens)
    metrics = manifest["metrics"]
    assert metrics["total_tokens"] >= 40_000_000, f"Token count {metrics['total_tokens']} < 40M"
    assert metrics["train_tokens_total"] > 38_000_000
    assert metrics["dev_tokens_total"] > 1_800_000
    assert metrics["test_leakage_detected"] == 0

    # 2. Artifact file existence and size consistency
    train_bin = ROOT / "data/training/causal_balanced_v4/train_tokens.bin"
    val_bin = ROOT / "data/training/causal_balanced_v4/val_tokens.bin"
    assert train_bin.exists()
    assert val_bin.exists()
    assert train_bin.stat().st_size == metrics["train_tokens_total"] * 2
    assert val_bin.stat().st_size == metrics["dev_tokens_total"] * 2

    # 3. Entity cap audit: US entity doc rate must be <= 0.25% (preventing argmax attractor)
    entity_audit = manifest["entity_and_attractor_audit"]
    assert float(entity_audit["v4_corpus_us_rate"].rstrip("%")) <= 0.25
    assert entity_audit["v4_corpus_us_docs_retained"] <= 350

    # 4. Domain diversity and non-dominance
    domains = manifest["domain_distribution"]
    assert len(domains) >= 5
    assert "computing_programming" in domains
    assert "everyday_objects_stories" in domains
    assert "elementary_science" in domains
    assert "language_and_education" in domains
    assert "world_history_geography" in domains
    # Ensure history does not excessively dominate (< 60% of tokens)
    assert domains["world_history_geography"]["percentage_of_tokens"] < 60.0

    # 5. Causal shift check on sample validation chunks
    val_chunks_p = ROOT / "data/training/causal_balanced_v4/val_causal_chunks.jsonl"
    assert val_chunks_p.exists()
    with open(val_chunks_p, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= 50:
                break
            chk = json.loads(line)
            inp = chk["input_ids"]
            tgt = chk["target_ids"]
            assert len(inp) == CONTEXT_LENGTH
            assert len(tgt) == CONTEXT_LENGTH
            assert inp[1:] == tgt[:-1]

