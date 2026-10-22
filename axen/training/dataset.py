"""
axen/training/dataset.py
========================
Dataset loader and formatting for AEXN Transformer training.

Features:
- Causal next-token windows
- Dialogue conversation formatting (USER / ASSISTANT)
- Assistant-only target masking (prompt tokens set to -100 so loss is only computed on response)
- Train/dev splitting
- Padding and EOS inclusion
"""

import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
import torch
from torch.utils.data import Dataset
from axen.model.tokenizer import AEXNTokenizer
from axen.model.transformer import CONTEXT_LENGTH


class CausalTextDataset(Dataset):
    """
    Chunked causal language modeling dataset for continuous text pretraining.
    Supports:
    - Pre-tokenized chunk JSONL files with 'input_ids' and 'target_ids'
    - Binary token files (.bin) containing uint16 token IDs
    - Raw text files (.txt) or list of token IDs
    - Document separation with EOS tokens and sliding windows
    """

    def __init__(
        self,
        source: Union[List[int], List[Dict], str, Path],
        context_length: int = CONTEXT_LENGTH,
        stride: Optional[int] = None,
        tokenizer: Optional[AEXNTokenizer] = None,
    ):
        self.context_length = context_length
        self.stride = stride or context_length
        self.samples: List[Tuple[torch.Tensor, torch.Tensor]] = []

        if isinstance(source, (str, Path)):
            p = Path(source)
            if not p.exists():
                raise FileNotFoundError(f"Source file not found: {source}")

            if p.suffix.lower() == ".bin":
                import numpy as np
                arr = np.fromfile(str(p), dtype=np.uint16).astype(int).tolist()
                self._slice_tokens(arr)
            elif p.suffix.lower() == ".jsonl":
                # Check whether file contains pre-tokenized chunks or text documents
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        line_str = line.strip()
                        if not line_str:
                            continue
                        try:
                            d = json.loads(line_str)
                            if "input_ids" in d and "target_ids" in d:
                                x = torch.tensor(d["input_ids"], dtype=torch.long)
                                y = torch.tensor(d["target_ids"], dtype=torch.long)
                                self.samples.append((x, y))
                            elif "text" in d:
                                tok = tokenizer or AEXNTokenizer()
                                toks = tok.encode(d["text"]) + [tok.eos_token_id]
                                self._slice_tokens(toks)
                        except Exception:
                            pass
            elif p.suffix.lower() == ".txt":
                tok = tokenizer or AEXNTokenizer()
                text = p.read_text(encoding="utf-8", errors="ignore")
                toks = tok.encode(text)
                self._slice_tokens(toks)
        elif isinstance(source, list):
            if source and isinstance(source[0], dict):
                for d in source:
                    if "input_ids" in d and "target_ids" in d:
                        x = torch.tensor(d["input_ids"], dtype=torch.long)
                        y = torch.tensor(d["target_ids"], dtype=torch.long)
                        self.samples.append((x, y))
                    elif "text" in d:
                        tok = tokenizer or AEXNTokenizer()
                        toks = tok.encode(d["text"]) + [tok.eos_token_id]
                        self._slice_tokens(toks)
            elif source and isinstance(source[0], (int, torch.Tensor)):
                raw_ints = [int(i) for i in source]
                self._slice_tokens(raw_ints)

    def _slice_tokens(self, token_ids: List[int]) -> None:
        seq_len = self.context_length + 1
        for i in range(0, len(token_ids) - seq_len + 1, self.stride):
            chunk = token_ids[i : i + seq_len]
            x = torch.tensor(chunk[:-1], dtype=torch.long)
            y = torch.tensor(chunk[1:], dtype=torch.long)
            self.samples.append((x, y))

        if not self.samples and len(token_ids) > 1:
            x = torch.tensor(token_ids[:-1], dtype=torch.long)
            y = torch.tensor(token_ids[1:], dtype=torch.long)
            self.samples.append((x, y))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


class DialogueSFTDataset(Dataset):
    """
    Conversational SFT Dataset with Assistant-Only Response Masking.
    
    Format:
    [
      {"prompt": "What is water?", "response": "Water is a chemical compound consisting of two hydrogen atoms and one oxygen atom (H2O)."}
    ]
    or
    [
      {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
    ]
    """

    def __init__(
        self,
        records: List[Dict],
        tokenizer: AEXNTokenizer,
        max_seq_len: int = CONTEXT_LENGTH,
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._build_dataset(records)

    def _build_dataset(self, records: List[Dict]) -> None:
        for rec in records:
            if not isinstance(rec, dict):
                continue

            prompt_text = None
            resp_text = None

            # Support diverse schema conventions present in rights-cleared project datasets
            if "prompt" in rec and "response" in rec:
                prompt_text = f"USER: {str(rec['prompt']).strip()}\nASSISTANT: "
                resp_text = str(rec["response"]).strip()
            elif "input" in rec and "target" in rec:
                prompt_text = f"USER: {str(rec['input']).strip()}\nASSISTANT: "
                resp_text = str(rec["target"]).strip()
            elif "instruction" in rec and "output" in rec:
                prompt_text = f"USER: {str(rec['instruction']).strip()}\nASSISTANT: "
                resp_text = str(rec["output"]).strip()
            elif "messages" in rec:
                msgs = rec["messages"]
                p_parts = []
                for m in msgs:
                    role = m.get("role", "user")
                    content = str(m.get("content", "")).strip()
                    if role == "assistant":
                        resp_text = content
                    else:
                        p_parts.append(f"{role.upper()}: {content}")
                if resp_text and p_parts:
                    p_parts.append("ASSISTANT: ")
                    prompt_text = "\n".join(p_parts)

            if not prompt_text or not resp_text:
                continue

            prompt_ids = self.tokenizer.encode(prompt_text)
            resp_ids = self.tokenizer.encode(resp_text) + [self.tokenizer.eos_token_id]

            full_ids = prompt_ids + resp_ids
            if len(full_ids) > self.max_seq_len + 1:
                # Truncate prompt from left if sequence exceeds max context length
                overflow = len(full_ids) - (self.max_seq_len + 1)
                prompt_ids = prompt_ids[overflow:]
                full_ids = prompt_ids + resp_ids

            input_ids = full_ids[:-1]
            # Targets: mask prompt tokens with -100 so loss is only computed on response tokens
            mask_len = max(0, len(prompt_ids) - 1)
            target_ids = [-100] * mask_len + resp_ids
            target_ids = target_ids[: len(input_ids)]

            # Attention mask for causal decoding
            seq_len = len(input_ids)
            attention_mask = [1] * seq_len

            # Pad up to max_seq_len
            if len(input_ids) < self.max_seq_len:
                pad_len = self.max_seq_len - len(input_ids)
                input_ids = input_ids + [self.tokenizer.pad_token_id] * pad_len
                target_ids = target_ids + [-100] * pad_len
                attention_mask = attention_mask + [0] * pad_len

            self.samples.append((
                torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(target_ids, dtype=torch.long),
                torch.tensor(attention_mask, dtype=torch.float32),
            ))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.samples[idx]


def load_records_from_file(path: Union[str, Path]) -> List[Dict]:
    """Load JSONL or JSON records from file path."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    records = []
    if p.suffix.lower() == ".jsonl":
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if line_str:
                    try:
                        records.append(json.loads(line_str))
                    except Exception:
                        pass
    elif p.suffix.lower() == ".json":
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                records = data
            elif isinstance(data, dict):
                records = [data]
    return records


def split_train_dev(
    data: Union[List, Dataset], dev_ratio: float = 0.1, seed: int = 42
) -> Tuple[List, List]:
    """Deterministically split data into train and development sets."""
    import random

    rng = random.Random(seed)
    items = list(data)
    rng.shuffle(items)
    dev_size = max(1, int(len(items) * dev_ratio)) if len(items) > 1 else 0
    dev_set = items[:dev_size]
    train_set = items[dev_size:]
    return train_set, dev_set

