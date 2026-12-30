#!/usr/bin/env python3
"""Modified Transformer Encoder classifier for CHB-MIT CWT scalograms (23 x 32).

Preserves the exact Step 5 interface (input: [B, 23, 32], output: (logits, embedding))
while introducing targeted, paper-backed modifications inside the Transformer Encoder
(no Conformer CNN stem, no external GNN):

  1. DSRT Squeeze-and-Excitation (SE) Channel & Spectral Recalibration
     (Chen et al., IEEE TNSRE 2026) prior to token encoding.
  2. Modified Pre-LN Transformer Encoder Layer featuring:
     - Selectable RMSNorm / LayerNorm
     - Multi-Head Self-Attention with learnable inter-channel bias & head temperature
     - Selectable Gated FFN (SwiGLU / GEGLU) or ReLU^2 / GELU
     - DropPath (stochastic depth) for cross-patient generalization
  3. SleepConFormer Channel Confidence Residual Gating (SCE)
     (Li et al., IEEE TBME 2026, Eqs. 3-8) with optional auxiliary supervision.
  4. DBConformer Channel Attention Pooling
     (Wang & Wu, IEEE JBHI 2026, Eqs. 11-13) replacing naive mean pooling and
     exposing per-channel saliency weights for neurophysiological XAI.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

TOKEN_DIM = 32
CHANNELS = 23

# Canonical CHB-MIT 10-20 bipolar montage (23 channels matching prepare_features.py).
CANONICAL_CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8-0", "P8-O2",
    "FZ-CZ", "CZ-PZ", "P7-T7", "T7-FT9",
    "FT9-FT10", "FT10-T8", "T8-P8-1",
]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (mean-free variance scaling)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def build_norm(norm_type: str, dim: int) -> nn.Module:
    if norm_type == "rmsnorm":
        return RMSNorm(dim)
    if norm_type == "layernorm":
        return nn.LayerNorm(dim)
    raise ValueError(f"Unsupported norm_type={norm_type!r}; choose 'rmsnorm' or 'layernorm'.")


class DropPath(nn.Module):
    """Per-sample stochastic depth regularization for residual branches."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        if not 0.0 <= drop_prob < 1.0:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}")
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * mask


class SEChannelSpectralGate(nn.Module):
    """Lightweight Squeeze-and-Excitation recalibration over channels & scales (DSRT)."""

    def __init__(
        self,
        num_channels: int = CHANNELS,
        token_dim: int = TOKEN_DIM,
        reduction: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.token_dim = token_dim
        c_mid = max(4, num_channels // reduction)
        f_mid = max(4, token_dim // reduction)
        self.channel_fc = nn.Sequential(
            nn.Linear(num_channels, c_mid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(c_mid, num_channels),
            nn.Sigmoid(),
        )
        self.spectral_fc = nn.Sequential(
            nn.Linear(token_dim, f_mid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(f_mid, token_dim),
            nn.Sigmoid(),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.size(1) != self.num_channels or x.size(2) != self.token_dim:
            raise ValueError(
                f"Expected shape (*, {self.num_channels}, {self.token_dim}), got {tuple(x.shape)}."
            )
        ch_scale = self.channel_fc(x.mean(dim=-1))  # (B, C)
        sp_scale = self.spectral_fc(x.mean(dim=1))  # (B, F)
        recalibrated = x * ch_scale.unsqueeze(-1) * sp_scale.unsqueeze(1)
        return recalibrated, ch_scale, sp_scale


class ChannelMultiHeadSelfAttention(nn.Module):
    """MHSA with optional learnable pairwise channel bias and per-head temperature."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_channels: int = CHANNELS,
        dropout: float = 0.1,
        use_rel_bias: bool = True,
        use_attn_temp: bool = True,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead.")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = self.head_dim ** -0.5
        self.use_rel_bias = use_rel_bias
        self.use_attn_temp = use_attn_temp

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, d_model)

        if self.use_rel_bias:
            self.rel_channel_bias = nn.Parameter(
                torch.zeros(1, nhead, num_channels, num_channels)
            )
        else:
            self.register_parameter("rel_channel_bias", None)

        if self.use_attn_temp:
            self.logit_scale = nn.Parameter(torch.zeros(1, nhead, 1, 1))
        else:
            self.register_parameter("logit_scale", None)

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, n_tok, dim = x.shape
        qkv = self.qkv(x).view(bsz, n_tok, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if self.logit_scale is not None:
            logits = logits * torch.exp(torch.clamp(self.logit_scale, min=-1.5, max=1.5))
        if self.rel_channel_bias is not None:
            logits = logits + self.rel_channel_bias[:, :, :n_tok, :n_tok]

        attn_probs = torch.softmax(logits, dim=-1)
        out = torch.matmul(self.attn_drop(attn_probs), v)
        out = out.transpose(1, 2).reshape(bsz, n_tok, dim)
        out = self.proj(out)
        return out, (attn_probs if return_attn else None)


class FeedForwardBlock(nn.Module):
    """Encoder FFN supporting SwiGLU, GEGLU, ReLU^2, and standard GELU."""

    def __init__(
        self,
        d_model: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        ffn_type: str = "swiglu",
    ):
        super().__init__()
        if ffn_type not in {"swiglu", "geglu", "relu2", "gelu"}:
            raise ValueError(f"Unsupported ffn_type={ffn_type!r}.")
        self.ffn_type = ffn_type
        self.drop = nn.Dropout(dropout)

        if ffn_type in {"swiglu", "geglu"}:
            # 2/3 scaling keeps parameter count comparable to a 2-layer MLP of width dim_feedforward.
            hidden_dim = max(16, (2 * dim_feedforward) // 3)
            self.fc_in = nn.Linear(d_model, 2 * hidden_dim)
            self.fc_out = nn.Linear(hidden_dim, d_model)
        else:
            self.fc_in = nn.Linear(d_model, dim_feedforward)
            self.fc_out = nn.Linear(dim_feedforward, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ffn_type == "swiglu":
            gate, value = self.fc_in(x).chunk(2, dim=-1)
            return self.fc_out(self.drop(F.silu(gate) * value))
        if self.ffn_type == "geglu":
            gate, value = self.fc_in(x).chunk(2, dim=-1)
            return self.fc_out(self.drop(F.gelu(gate) * value))
        if self.ffn_type == "relu2":
            return self.fc_out(self.drop(F.relu(self.fc_in(x)).pow(2)))
        return self.fc_out(self.drop(F.gelu(self.fc_in(x))))


class ModifiedTransformerEncoderLayer(nn.Module):
    """Pre-LN Modified Transformer Encoder layer."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        num_channels: int = CHANNELS,
        dropout: float = 0.1,
        drop_path: float = 0.0,
        norm_type: str = "rmsnorm",
        ffn_type: str = "swiglu",
        use_rel_bias: bool = True,
        use_attn_temp: bool = True,
    ):
        super().__init__()
        self.norm1 = build_norm(norm_type, d_model)
        self.self_attn = ChannelMultiHeadSelfAttention(
            d_model=d_model,
            nhead=nhead,
            num_channels=num_channels,
            dropout=dropout,
            use_rel_bias=use_rel_bias,
            use_attn_temp=use_attn_temp,
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.drop_path1 = DropPath(drop_path)

        self.norm2 = build_norm(norm_type, d_model)
        self.ffn = FeedForwardBlock(
            d_model=d_model,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            ffn_type=ffn_type,
        )
        self.ffn_dropout = nn.Dropout(dropout)
        self.drop_path2 = DropPath(drop_path)

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, attn_probs = self.self_attn(self.norm1(x), return_attn=return_attn)
        x = x + self.drop_path1(self.attn_dropout(attn_out))
        ffn_out = self.ffn(self.norm2(x))
        x = x + self.drop_path2(self.ffn_dropout(ffn_out))
        return x, attn_probs


class ChannelConfidenceGate(nn.Module):
    """Channel-level Confidence Residual Gating (SleepConFormer SCE, Eqs. 4-8)."""

    def __init__(self, d_model: int, temperature: float = 1.0):
        super().__init__()
        if temperature <= 0.0:
            raise ValueError("sce_temperature must be positive.")
        self.temperature = float(temperature)
        self.cls_head = nn.Linear(d_model, 2)
        self.proj_gate = nn.Linear(2, d_model)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits_2c = self.cls_head(h)  # (B, C, 2)
        probs = torch.softmax(logits_2c / self.temperature, dim=-1)
        gate = torch.sigmoid(self.proj_gate(probs))
        h_refined = h + torch.tanh(self.alpha) * torch.tanh(h * gate)
        aux_channel_logits = logits_2c[..., 1] - logits_2c[..., 0]  # (B, C)
        return h_refined, aux_channel_logits


class ChannelAttentionPooling(nn.Module):
    """DBConformer Channel Attention Pooling (Eqs. 11-13) returning pooled vector + weights."""

    def __init__(self, d_model: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_model)
        self.w2 = nn.Linear(d_model, 1, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.w2(torch.tanh(self.w1(x)))  # (B, C, 1)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(weights * x, dim=1)
        return pooled, weights.squeeze(-1)


class ModifiedTransformerEncoderClassifier(nn.Module):
    """Drop-in replacement for step05 TransformerEncoderClassifier with Encoder upgrades."""

    def __init__(
        self,
        token_dim: int = TOKEN_DIM,
        num_channels: int = CHANNELS,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.15,
        drop_path: float = 0.10,
        norm_type: str = "rmsnorm",
        ffn_type: str = "swiglu",
        pool_type: str = "attn_pool",
        use_se_gate: bool = True,
        se_reduction: int = 4,
        use_rel_bias: bool = True,
        use_attn_temp: bool = True,
        use_sce_gate: bool = True,
        sce_temperature: float = 1.0,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead.")
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")
        if pool_type not in {"attn_pool", "mean"}:
            raise ValueError(f"Unsupported pool_type={pool_type!r}; choose 'attn_pool' or 'mean'.")

        self.token_dim = token_dim
        self.num_channels = num_channels
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.pool_type = pool_type
        self.use_se_gate = use_se_gate
        self.use_sce_gate = use_sce_gate

        self.se_gate = (
            SEChannelSpectralGate(
                num_channels=num_channels,
                token_dim=token_dim,
                reduction=se_reduction,
                dropout=min(dropout, 0.2),
            )
            if use_se_gate
            else None
        )
        self.input_proj = nn.Linear(token_dim, d_model)
        self.position = nn.Parameter(torch.zeros(1, num_channels, d_model))
        self.embed_drop = nn.Dropout(dropout)

        dp_rates = torch.linspace(0.0, drop_path, steps=num_layers).tolist()
        self.layers = nn.ModuleList(
            [
                ModifiedTransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    num_channels=num_channels,
                    dropout=dropout,
                    drop_path=dp_rates[idx],
                    norm_type=norm_type,
                    ffn_type=ffn_type,
                    use_rel_bias=use_rel_bias,
                    use_attn_temp=use_attn_temp,
                )
                for idx in range(num_layers)
            ]
        )

        self.sce_gate = (
            ChannelConfidenceGate(d_model=d_model, temperature=sce_temperature)
            if use_sce_gate
            else None
        )
        self.pool = ChannelAttentionPooling(d_model) if pool_type == "attn_pool" else None
        self.norm = build_norm(norm_type, d_model)
        self.classifier = nn.Linear(d_model, 1)

    def forward(
        self, features: torch.Tensor, return_details: bool = False
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]
    ):
        ch_scale: torch.Tensor | None = None
        sp_scale: torch.Tensor | None = None
        if self.se_gate is not None:
            features, ch_scale, sp_scale = self.se_gate(features)

        x = self.input_proj(features) + self.position[:, : features.size(1)]
        x = self.embed_drop(x)

        attn_maps: list[torch.Tensor] = []
        for layer in self.layers:
            x, attn = layer(x, return_attn=return_details)
            if attn is not None:
                attn_maps.append(attn)

        aux_channel_logits: torch.Tensor | None = None
        if self.sce_gate is not None:
            x, aux_channel_logits = self.sce_gate(x)

        if self.pool is not None:
            pooled, channel_attn = self.pool(x)
        else:
            pooled = x.mean(dim=1)
            channel_attn = features.new_full(
                (features.size(0), features.size(1)), 1.0 / features.size(1)
            )

        embedding = self.norm(pooled)
        logit = self.classifier(embedding).squeeze(-1)

        if not return_details:
            return logit, embedding

        details: dict[str, Any] = {
            "channel_attn": channel_attn,
            "se_channel_scale": ch_scale,
            "se_spectral_scale": sp_scale,
            "sce_channel_logits": aux_channel_logits,
            "attn_maps": attn_maps,
        }
        return logit, embedding, details

    def embed(self, features: torch.Tensor) -> torch.Tensor:
        return self.forward(features, return_details=False)[1]


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
