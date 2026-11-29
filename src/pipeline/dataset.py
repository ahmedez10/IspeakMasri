"""PyTorch Dataset and collator for Chatterbox Multilingual T3 fine-tuning."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class ChatterboxNileDataset(Dataset):
    """Loads preprocessed .pt utterances from a manifest JSON."""

    def __init__(
        self,
        manifest_path: str | Path,
        start_text_token: int = 255,
        stop_text_token: int = 0,
        start_speech_token: int = 6561,
        max_text_len: int = 256,
        max_speech_len: int = 850,
        drop_cond_prob: float = 0.2,
        max_items: Optional[int] = None,
    ) -> None:
        self.records: List[Dict[str, Any]] = json.loads(
            Path(manifest_path).read_text(encoding="utf-8")
        )
        if max_items is not None:
            self.records = self.records[:max_items]

        self.start_text_token = start_text_token
        self.stop_text_token = stop_text_token
        self.start_speech_token = start_speech_token
        self.max_text_len = max_text_len
        self.max_speech_len = max_speech_len
        self.drop_cond_prob = drop_cond_prob

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        data = torch.load(rec["pt_path"], weights_only=True)

        text_tokens = data["text_tokens"].long()
        if text_tokens.size(0) > self.max_text_len - 2:
            text_tokens = text_tokens[: self.max_text_len - 2]
        text_tokens = torch.cat([
            torch.tensor([self.start_text_token], dtype=torch.long),
            text_tokens,
            torch.tensor([self.stop_text_token], dtype=torch.long),
        ])

        speech_tokens = data["speech_tokens"].long()
        if speech_tokens.size(0) > self.max_speech_len - 1:
            speech_tokens = speech_tokens[: self.max_speech_len - 1]
        speech_tokens = torch.cat([
            torch.tensor([self.start_speech_token], dtype=torch.long),
            speech_tokens,
        ])

        speaker_emb = data["speaker_emb"].float()
        prompt_tokens = data["prompt_tokens"].long()

        if self.drop_cond_prob > 0.0 and random.random() < self.drop_cond_prob:
            speaker_emb = torch.zeros_like(speaker_emb)
            prompt_tokens = torch.zeros(1, dtype=torch.long)

        return {
            "text_tokens": text_tokens,
            "speech_tokens": speech_tokens,
            "speaker_emb": speaker_emb,
            "prompt_tokens": prompt_tokens,
        }


def collate_t3_batch(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Pad variable-length sequences and track original lengths."""
    text_tokens = pad_sequence(
        [x["text_tokens"] for x in batch], batch_first=True, padding_value=0
    )
    speech_tokens = pad_sequence(
        [x["speech_tokens"] for x in batch], batch_first=True, padding_value=0
    )
    prompt_tokens = pad_sequence(
        [x["prompt_tokens"] for x in batch], batch_first=True, padding_value=0
    )
    speaker_embs = torch.stack([x["speaker_emb"] for x in batch])

    text_lens = torch.tensor([len(x["text_tokens"]) for x in batch], dtype=torch.long)
    speech_lens = torch.tensor([len(x["speech_tokens"]) for x in batch], dtype=torch.long)

    return {
        "text_tokens": text_tokens,
        "text_token_lens": text_lens,
        "speech_tokens": speech_tokens,
        "speech_token_lens": speech_lens,
        "speaker_emb": speaker_embs,
        "prompt_tokens": prompt_tokens,
    }
