"""Journal-grade Conformer-style EEG Transformer with XAI attention hooks.

Unifies both existing project pipelines under one modular architecture:

    input_mode="signal_1d" : (B, L) or (B, 1, L)  -> University of Bonn single-channel EEG
    input_mode="tokens_2d" : (B, C, F)            -> CHB-MIT 23-channel scalogram tokens

Key upgrades over the original baseline TransformerEncoderClassifier:
  1. Multi-scale overlapping Conv1D stem (signal_1d) / feature-mixing stem (tokens_2d)
     to capture local spikes, sharp waves, and rhythmic bursts before self-attention.
  2. Conformer encoder blocks: optional Macaron half-step FFNs, explicit MHSA that
     exposes attention maps (B, H, N, N), and a depthwise-separable Conv module.
  3. Configurable pooling: gated Attention Pooling (returns token importance weights),
     [CLS] token, mean+max pooling, or baseline mean pooling.
  4. DropPath (stochastic depth), optional RMSNorm, and multi-class head support.
  5. Drop-in forward signature: (logits, embedding) when return_attention=False, or
     (logits, embedding, xai_dict) when return_attention=True.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

InputMode = Literal["signal_1d", "tokens_2d"]
StemType = Literal["conv", "patch"]
PoolingType = Literal["attention", "cls", "mean_max", "mean"]
PosEncType = Literal["learnable", "sinusoidal", "none"]
NormType = Literal["layernorm", "rmsnorm"]


@dataclass
class JournalTransformerConfig:
    # Input specification
    input_mode: InputMode = "signal_1d"
    segment_length: int = 1024  # signal_1d: samples per segment
    patch_size: int = 32        # signal_1d: stride / patch width (tokens = segment_length // patch_size)
    num_tokens: int = 23        # tokens_2d: number of channels (e.g., 23 for CHB-MIT)
    token_dim: int = 32         # tokens_2d: feature dim per token (e.g., 32 CWT scales)

    # Stem
    stem_type: StemType = "conv"
    stem_kernels: tuple[int, ...] = (15, 31, 63)  # signal_1d multi-scale Conv1D kernels

    # Encoder
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.15
    attn_dropout: float = 0.1
    drop_path_rate: float = 0.1
    use_conv_module: bool = True
    conv_kernel_size: int = 7
    use_macaron_ffn: bool = True
    norm_type: NormType = "layernorm"
    positional_encoding: PosEncType = "learnable"

    # Pooling & head
    pooling: PoolingType = "attention"
    head_dropout: float = 0.1
    num_classes: int = 1  # 1 -> binary BCE logit squeezed to (B,)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["stem_kernels"] = list(self.stem_kernels)
        return payload

    @property
    def expected_tokens(self) -> int:
        if self.input_mode == "signal_1d":
            if self.segment_length % self.patch_size != 0:
                raise ValueError(
                    f"segment_length ({self.segment_length}) must be divisible by patch_size ({self.patch_size})."
                )
            return self.segment_length // self.patch_size
        return self.num_tokens


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no mean subtraction)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


def make_norm(dim: int, norm_type: NormType) -> nn.Module:
    if norm_type == "layernorm":
        return nn.LayerNorm(dim)
    if norm_type == "rmsnorm":
        return RMSNorm(dim)
    raise ValueError(f"Unknown norm_type: {norm_type!r}")


class DropPath(nn.Module):
    """Stochastic depth per sample for residual branches."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob).div_(keep_prob)
        return x * mask


class PatchEmbedding1D(nn.Module):
    """Baseline non-overlapping 1D patch projection (matches bonn_transformer/model.py)."""

    def __init__(self, patch_size: int, d_model: int):
        super().__init__()
        self.patch_size = patch_size
        self.input_proj = nn.Linear(patch_size, d_model)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        if signal.ndim == 3:
            signal = signal.squeeze(1)
        batch, length = signal.shape
        if length % self.patch_size != 0:
            raise ValueError(f"Signal length {length} not divisible by patch_size {self.patch_size}.")
        patches = signal.reshape(batch, length // self.patch_size, self.patch_size)
        return self.input_proj(patches)


class MultiScaleConvStem1D(nn.Module):
    """Overlapping multi-scale Conv1D stem for raw single-channel EEG.

    Parallel convolution kernels capture different temporal scales simultaneously
    (e.g., sharp epileptiform spikes vs. slower rhythmic discharges) before token
    projection at stride = patch_size.
    """

    def __init__(
        self,
        patch_size: int,
        d_model: int,
        kernels: tuple[int, ...] = (15, 31, 63),
        dropout: float = 0.1,
    ):
        super().__init__()
        if not kernels:
            raise ValueError("stem_kernels must be non-empty.")
        self.patch_size = patch_size
        base_channels = max(d_model // len(kernels), 8)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(
                    in_channels=1,
                    out_channels=base_channels,
                    kernel_size=k,
                    stride=patch_size,
                    padding=k // 2,
                    bias=False,
                ),
                nn.BatchNorm1d(base_channels),
                nn.GELU(),
            )
            for k in kernels
        ])
        self.proj = nn.Sequential(
            nn.Conv1d(base_channels * len(kernels), d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        if signal.ndim == 2:
            signal = signal.unsqueeze(1)
        # Ensure exact expected token count L // patch_size for both even and odd kernels.
        target_tokens = signal.size(-1) // self.patch_size
        features = [branch(signal)[..., :target_tokens] for branch in self.branches]
        merged = self.proj(torch.cat(features, dim=1))
        return merged.transpose(1, 2)  # (B, N, d_model)


class TokenFeatureStem2D(nn.Module):
    """Projection + optional depthwise-separable Conv1D stem for (B, C, F) tokens."""

    def __init__(
        self,
        token_dim: int,
        d_model: int,
        use_conv: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(token_dim, d_model)
        self.use_conv = use_conv
        if use_conv:
            # Capture local spectral/feature patterns inside each channel token before attention.
            self.feat_conv = nn.Sequential(
                nn.Conv1d(1, 8, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm1d(8),
                nn.GELU(),
                nn.Conv1d(8, 1, kernel_size=3, padding=1, bias=True),
            )
            self.drop = nn.Dropout(dropout)
            self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.use_conv:
            batch, num_tokens, feat_dim = tokens.shape
            local = self.feat_conv(tokens.reshape(batch * num_tokens, 1, feat_dim))
            tokens = tokens + self.scale * self.drop(local.reshape(batch, num_tokens, feat_dim))
        return self.input_proj(tokens)


class PositionalEncoding(nn.Module):
    """Learnable, fixed sinusoidal, or disabled positional encoding."""

    def __init__(self, max_tokens: int, d_model: int, kind: PosEncType = "learnable"):
        super().__init__()
        self.kind = kind
        if kind == "learnable":
            position = torch.zeros(1, max_tokens, d_model)
            nn.init.trunc_normal_(position, std=0.02)
            self.position = nn.Parameter(position)
        elif kind == "sinusoidal":
            pos = torch.arange(max_tokens, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
            table = torch.zeros(1, max_tokens, d_model)
            table[0, :, 0::2] = torch.sin(pos * div)
            table[0, :, 1::2] = torch.cos(pos * div[: table[0, :, 1::2].size(-1)])
            self.register_buffer("position", table)
        elif kind == "none":
            self.position = None
        else:
            raise ValueError(f"Unknown positional_encoding: {kind!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "none":
            return x
        return x + self.position[:, : x.size(1)]


class MultiHeadSelfAttention(nn.Module):
    """Explicit MHSA that returns post-softmax attention maps (B, H, N, N) when requested."""

    def __init__(self, d_model: int, nhead: int, attn_dropout: float = 0.1, proj_dropout: float = 0.1):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(proj_dropout)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch, num_tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, num_tokens, 3, self.nhead, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, D)
        q, k, v = qkv.unbind(0)

        attn_weights: torch.Tensor | None = None
        if return_attention:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn_probs = F.softmax(scores, dim=-1)
            attn_weights = attn_probs.detach()
            attn_probs = self.attn_drop(attn_probs)
            out = torch.matmul(attn_probs, v)
        else:
            drop_p = self.attn_drop.p if self.training else 0.0
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)

        out = out.transpose(1, 2).reshape(batch, num_tokens, dim)
        out = self.proj_drop(self.proj(out))
        return out, attn_weights


class ConformerConvModule(nn.Module):
    """Conformer depthwise-separable convolution block (Gulati et al., 2020)."""

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 7,
        dropout: float = 0.1,
        norm_type: NormType = "layernorm",
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"conv_kernel_size ({kernel_size}) must be odd for symmetric padding.")
        self.norm = make_norm(d_model, norm_type)
        self.pointwise_in = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
            bias=False,
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.activation = nn.SiLU()
        self.pointwise_out = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x).transpose(1, 2)       # (B, C, N)
        x = F.glu(self.pointwise_in(x), dim=1) # (B, C, N)
        x = self.depthwise(x)
        x = self.activation(self.batch_norm(x))
        x = self.dropout(self.pointwise_out(x))
        return x.transpose(1, 2)               # (B, N, C)


class FeedForwardModule(nn.Module):
    """Pre-norm position-wise feed-forward network."""

    def __init__(
        self,
        d_model: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        norm_type: NormType = "layernorm",
    ):
        super().__init__()
        self.norm = make_norm(d_model, norm_type)
        self.net = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x))


class ConformerEncoderBlock(nn.Module):
    """Conformer block: [0.5*FFN] -> MHSA -> [ConvModule] -> (0.5|1.0)*FFN -> FinalNorm."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.15,
        attn_dropout: float = 0.1,
        drop_path: float = 0.0,
        use_conv_module: bool = True,
        conv_kernel_size: int = 7,
        use_macaron_ffn: bool = True,
        norm_type: NormType = "layernorm",
        has_cls_token: bool = False,
    ):
        super().__init__()
        self.use_macaron_ffn = use_macaron_ffn
        self.use_conv_module = use_conv_module
        self.has_cls_token = has_cls_token
        self.ffn_scale = 0.5 if use_macaron_ffn else 1.0

        self.ffn1 = (
            FeedForwardModule(d_model, dim_feedforward, dropout, norm_type)
            if use_macaron_ffn
            else None
        )
        self.attn_norm = make_norm(d_model, norm_type)
        self.attn = MultiHeadSelfAttention(d_model, nhead, attn_dropout=attn_dropout, proj_dropout=dropout)
        self.conv_module = (
            ConformerConvModule(d_model, kernel_size=conv_kernel_size, dropout=dropout, norm_type=norm_type)
            if use_conv_module
            else None
        )
        self.ffn2 = FeedForwardModule(d_model, dim_feedforward, dropout, norm_type)
        self.final_norm = make_norm(d_model, norm_type)
        self.drop_path = DropPath(drop_path)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.ffn1 is not None:
            x = x + self.drop_path(self.ffn_scale * self.ffn1(x))

        attn_out, attn_weights = self.attn(self.attn_norm(x), return_attention=return_attention)
        x = x + self.drop_path(attn_out)

        if self.conv_module is not None:
            if self.has_cls_token:
                # Keep [CLS] token outside the local 1D convolution.
                cls_tok, seq_tok = x[:, :1], x[:, 1:]
                seq_tok = seq_tok + self.drop_path(self.conv_module(seq_tok))
                x = torch.cat([cls_tok, seq_tok], dim=1)
            else:
                x = x + self.drop_path(self.conv_module(x))

        x = x + self.drop_path(self.ffn_scale * self.ffn2(x))
        x = self.final_norm(x)
        return x, attn_weights


class AttentionPooling(nn.Module):
    """Gated attention pooling (Ilse et al., MIL) returning embedding and weights (B, N)."""

    def __init__(self, d_model: int, hidden_dim: int | None = None, dropout: float = 0.0):
        super().__init__()
        hidden = hidden_dim or max(d_model // 2, 16)
        self.attn_v = nn.Linear(d_model, hidden)
        self.attn_u = nn.Linear(d_model, hidden)
        self.score = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gated = torch.tanh(self.attn_v(tokens)) * torch.sigmoid(self.attn_u(tokens))
        logits = self.score(self.drop(gated)).squeeze(-1)  # (B, N)
        weights = F.softmax(logits, dim=-1)                # (B, N)
        pooled = torch.bmm(weights.unsqueeze(1), tokens).squeeze(1)  # (B, d_model)
        return pooled, weights


class EEGJournalTransformer(nn.Module):
    """Unified Conformer/Transformer encoder for Bonn 1D and CHB-MIT 2D EEG."""

    def __init__(self, config: JournalTransformerConfig | None = None, **kwargs: Any):
        super().__init__()
        if config is None:
            config = JournalTransformerConfig(**kwargs)
        elif kwargs:
            raise ValueError("Pass either `config` or keyword arguments, not both.")
        self.config = config
        c = config

        # 1. Input stem
        if c.input_mode == "signal_1d":
            if c.stem_type == "conv":
                self.stem: nn.Module = MultiScaleConvStem1D(
                    patch_size=c.patch_size,
                    d_model=c.d_model,
                    kernels=c.stem_kernels,
                    dropout=c.dropout,
                )
            elif c.stem_type == "patch":
                self.stem = PatchEmbedding1D(c.patch_size, c.d_model)
            else:
                raise ValueError(f"Unknown stem_type: {c.stem_type!r}")
        elif c.input_mode == "tokens_2d":
            self.stem = TokenFeatureStem2D(
                token_dim=c.token_dim,
                d_model=c.d_model,
                use_conv=(c.stem_type == "conv"),
                dropout=c.dropout,
            )
        else:
            raise ValueError(f"Unknown input_mode: {c.input_mode!r}")

        # 2. Optional [CLS] token + positional encoding
        self.use_cls = c.pooling == "cls"
        if self.use_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, c.d_model))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        else:
            self.register_parameter("cls_token", None)

        max_tokens = c.expected_tokens + (1 if self.use_cls else 0)
        self.positional_encoding = PositionalEncoding(max_tokens, c.d_model, c.positional_encoding)
        self.embed_drop = nn.Dropout(c.dropout)

        # 3. Encoder blocks with linearly spaced DropPath
        dpr = torch.linspace(0, c.drop_path_rate, c.num_layers).tolist() if c.num_layers > 0 else []
        self.blocks = nn.ModuleList([
            ConformerEncoderBlock(
                d_model=c.d_model,
                nhead=c.nhead,
                dim_feedforward=c.dim_feedforward,
                dropout=c.dropout,
                attn_dropout=c.attn_dropout,
                drop_path=dpr[i],
                use_conv_module=c.use_conv_module,
                conv_kernel_size=c.conv_kernel_size,
                use_macaron_ffn=c.use_macaron_ffn,
                norm_type=c.norm_type,
                has_cls_token=self.use_cls,
            )
            for i in range(c.num_layers)
        ])

        # 4. Pooling & classifier head
        self.pooling_type = c.pooling
        if c.pooling == "attention":
            self.pool = AttentionPooling(c.d_model, dropout=c.head_dropout)
        elif c.pooling == "mean_max":
            self.pool_proj = nn.Linear(2 * c.d_model, c.d_model)
        elif c.pooling not in ("cls", "mean"):
            raise ValueError(f"Unknown pooling type: {c.pooling!r}")

        self.norm = make_norm(c.d_model, c.norm_type)
        self.head_drop = nn.Dropout(c.head_dropout)
        self.classifier = nn.Linear(c.d_model, c.num_classes)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        tokens = self.stem(x)
        if self.use_cls:
            cls = self.cls_token.expand(tokens.size(0), -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)
        tokens = self.embed_drop(self.positional_encoding(tokens))

        layer_attns: list[torch.Tensor] = []
        for block in self.blocks:
            tokens, attn_w = block(tokens, return_attention=return_attention)
            if return_attention and attn_w is not None:
                layer_attns.append(attn_w)

        pool_attn: torch.Tensor | None = None
        if self.pooling_type == "attention":
            pooled, raw_pool_attn = self.pool(tokens)
            pool_attn = raw_pool_attn.detach() if return_attention else None
        elif self.pooling_type == "cls":
            pooled = tokens[:, 0]
            if return_attention and layer_attns:
                # Average [CLS] -> signal token attention across heads in the final layer.
                pool_attn = layer_attns[-1].mean(dim=1)[:, 0, 1:].detach()
        elif self.pooling_type == "mean_max":
            pooled = self.pool_proj(torch.cat([tokens.mean(dim=1), tokens.amax(dim=1)], dim=-1))
        else:
            pooled = tokens.mean(dim=1)

        embedding = self.norm(pooled)
        logits = self.classifier(self.head_drop(embedding))
        if self.config.num_classes == 1:
            logits = logits.squeeze(-1)

        if return_attention:
            return logits, embedding, {
                "layer_attns": layer_attns,
                "pool_attn": pool_attn,
                "has_cls": self.use_cls,
            }
        return logits, embedding

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self(x)[1]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
