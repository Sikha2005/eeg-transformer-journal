"""Lightweight 1D Transformer Encoder for single-channel EEG.

Mirrors TransformerEncoderClassifier from the CHB-MIT pipeline
(outputs/step05_optuna_transformer.py) so results are directly comparable:

    CHB-MIT : (B, 23 channels, 32 scalogram features) -> 23 tokens of dim 32
    Bonn    : (B, L samples) -> L/32 patches of 32 samples -> L/32 tokens of dim 32

Everything after tokenisation is identical: Linear(token_dim -> d_model),
learnable positional embedding, pre-norm GELU TransformerEncoder,
mean pooling over tokens, LayerNorm, Linear(d_model -> 1) logit (BCE).
"""
from __future__ import annotations

import math

import torch
from torch import nn


class PatchEmbedding(nn.Module):
    """Split a 1D signal into non-overlapping patches and project each to d_model."""

    def __init__(self, patch_size: int, d_model: int):
        super().__init__()
        self.patch_size = patch_size
        # Same as CHB-MIT `input_proj` (a Linear on each token's features).
        self.input_proj = nn.Linear(patch_size, d_model)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:  # (B, L) -> (B, N, d_model)
        batch, length = signal.shape
        if length % self.patch_size:
            raise ValueError(f"Signal length {length} not divisible by patch size {self.patch_size}.")
        patches = signal.reshape(batch, length // self.patch_size, self.patch_size)
        return self.input_proj(patches)


class PositionalEncoding(nn.Module):
    """Learnable (default, as in CHB-MIT) or fixed sinusoidal positional encoding."""

    def __init__(self, num_tokens: int, d_model: int, kind: str = "learnable"):
        super().__init__()
        self.kind = kind
        if kind == "learnable":
            self.position = nn.Parameter(torch.zeros(1, num_tokens, d_model))
        elif kind == "sinusoidal":
            position = torch.arange(num_tokens).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
            table = torch.zeros(1, num_tokens, d_model)
            table[0, :, 0::2] = torch.sin(position * div_term)
            table[0, :, 1::2] = torch.cos(position * div_term)
            self.register_buffer("position", table)
        else:
            raise ValueError("positional encoding must be 'learnable' or 'sinusoidal'.")

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens + self.position[:, : tokens.size(1)]


class TransformerEncoderClassifier(nn.Module):
    def __init__(
        self,
        segment_length: int = 1024,
        patch_size: int = 32,
        d_model: int = 128,
        nhead: int = 2,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.15,
        positional_encoding: str = "learnable",
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead.")
        if segment_length % patch_size != 0:
            raise ValueError("segment_length must be divisible by patch_size.")
        num_tokens = segment_length // patch_size
        self.patch_embedding = PatchEmbedding(patch_size, d_model)
        self.positional_encoding = PositionalEncoding(num_tokens, d_model, positional_encoding)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,                      # multi-head self-attention
            dim_feedforward=dim_feedforward,  # position-wise feed-forward network
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,                  # pre-LayerNorm, as in CHB-MIT
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, signal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.positional_encoding(self.patch_embedding(signal))
        encoded = self.encoder(tokens)
        embedding = self.norm(encoded.mean(dim=1))
        return self.classifier(embedding).squeeze(-1), embedding


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
