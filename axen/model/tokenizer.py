"""
axen/model/tokenizer.py
=======================
Frozen 4096-token BPE Tokenizer Wrapper for AEXN AI.

Preserves special token IDs:
- <PAD>: 0
- <UNK>: 1
- <BOS>: 2
- <EOS>: 3
"""

import os
from pathlib import Path
from typing import List, Optional, Union
from tokenizers import Tokenizer


class AEXNTokenizer:
    """Wrapper around the frozen 4096-token BPE Tokenizer."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"

    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3

    DEFAULT_PATHS = [
        Path("data/tokenizer/aexn_bpe_v2_4096.json"),
        Path("data/training/aexn_bpe_v2_4096.json"),
    ]

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        if model_path is None:
            resolved = None
            for p in self.DEFAULT_PATHS:
                if p.exists():
                    resolved = p
                    break
            if resolved is None:
                # Search up from current file
                base = Path(__file__).resolve().parent.parent.parent
                for p in self.DEFAULT_PATHS:
                    candidate = base / p
                    if candidate.exists():
                        resolved = candidate
                        break
            if resolved is None:
                raise FileNotFoundError(f"Could not locate 4096-token BPE tokenizer in {self.DEFAULT_PATHS}")
            model_path = resolved

        self.path = Path(model_path)
        self._tokenizer = Tokenizer.from_file(str(self.path))
        self.vocab_size = self._tokenizer.get_vocab_size()
        assert self.vocab_size == 4096, f"Expected vocab size 4096, got {self.vocab_size}"

        self.pad_token_id = self._tokenizer.token_to_id(self.PAD_TOKEN) or self.PAD_ID
        self.unk_token_id = self._tokenizer.token_to_id(self.UNK_TOKEN) or self.UNK_ID
        self.bos_token_id = self._tokenizer.token_to_id(self.BOS_TOKEN) or self.BOS_ID
        self.eos_token_id = self._tokenizer.token_to_id(self.EOS_TOKEN) or self.EOS_ID

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        """Encode text to token IDs."""
        ids = self._tokenizer.encode(text).ids
        if add_special_tokens:
            return [self.bos_token_id] + ids + [self.eos_token_id]
        return ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs to string."""
        if skip_special_tokens:
            token_ids = [tid for tid in token_ids if tid not in (self.pad_token_id, self.bos_token_id, self.eos_token_id)]
        return self._tokenizer.decode(token_ids)

    def format_chat_prompt(self, user_message: str) -> str:
        """Format canonical single-turn dialogue prompt."""
        return f"USER: {user_message.strip()}\nASSISTANT: "

    def format_multi_turn(self, messages: List[dict]) -> str:
        """Format multi-turn conversation."""
        prompt = ""
        for m in messages:
            role = m.get("role", "user").upper()
            content = m.get("content", "").strip()
            prompt += f"{role}: {content}\n"
        if not prompt.endswith("ASSISTANT: \n") and not prompt.endswith("ASSISTANT: "):
            prompt += "ASSISTANT: "
        return prompt
