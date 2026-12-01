"""XLM-R encoder + 2-d regression head. Targets mapped [1,9] -> [0,1]."""
from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer


def invert_scale(y01: torch.Tensor) -> torch.Tensor:
    return y01 * 8.0 + 1.0


def scale_targets(y: torch.Tensor) -> torch.Tensor:
    return (y - 1.0) / 8.0


class EncoderRegressor(nn.Module):
    def __init__(self, model_name: str, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        h = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(h, 2))

    def forward(self, input_ids, attention_mask, **kwargs):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]
        return self.head(cls)


def encode_batch(tokenizer, aspects, texts, prefixes=None, max_length=128):
    if prefixes:
        left = [f"{p} {a}" for p, a in zip(prefixes, aspects)]
    else:
        left = list(aspects)
    return tokenizer(
        left,
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def load_tokenizer(model_name: str):
    return AutoTokenizer.from_pretrained(model_name)
