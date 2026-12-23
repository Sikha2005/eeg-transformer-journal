"""Explainability (XAI) utilities for EEGJournalTransformer attention maps."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def attention_rollout(
    layer_attns: Sequence[torch.Tensor],
    head_fusion: str = "mean",
    residual_weight: float = 0.5,
) -> np.ndarray:
    """Compute Attention Rollout (Abnar & Zuidema, 2020) across encoder layers.

    Args:
        layer_attns: sequence of tensors of shape (B, H, N, N).
        head_fusion: "mean", "max", or "min" across attention heads.
        residual_weight: blend weight for identity skip connection in (0, 1).

    Returns:
        NumPy array of shape (B, N, N).
    """
    if not layer_attns:
        raise ValueError("layer_attns must contain at least one layer.")
    device = layer_attns[0].device
    batch, _, num_tokens, _ = layer_attns[0].shape
    eye = torch.eye(num_tokens, device=device).unsqueeze(0).expand(batch, -1, -1)
    result = eye.clone()

    for attn in layer_attns:
        if head_fusion == "mean":
            fused = attn.mean(dim=1)
        elif head_fusion == "max":
            fused = attn.amax(dim=1)
        elif head_fusion == "min":
            fused = attn.amin(dim=1)
        else:
            raise ValueError(f"Unknown head_fusion: {head_fusion!r}")

        blended = residual_weight * eye + (1.0 - residual_weight) * fused
        blended = blended / blended.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        result = torch.bmm(blended, result)

    return result.detach().cpu().numpy()


def summarize_token_importance(
    xai_dict: dict,
    prefer_pool_attn: bool = True,
) -> np.ndarray:
    """Return normalized per-token importance scores (B, N_signal_tokens)."""
    has_cls = bool(xai_dict.get("has_cls", False))
    pool_attn = xai_dict.get("pool_attn")
    if prefer_pool_attn and pool_attn is not None:
        weights = pool_attn.detach().cpu().numpy()
        if has_cls and weights.shape[1] == xai_dict["layer_attns"][-1].shape[-1]:
            weights = weights[:, 1:]
    else:
        rollout = attention_rollout(xai_dict["layer_attns"])
        if has_cls:
            weights = rollout[:, 0, 1:]
        else:
            weights = rollout.mean(axis=1)

    denom = np.maximum(weights.sum(axis=-1, keepdims=True), 1e-8)
    return weights / denom


def plot_attention_heatmap(
    matrix: np.ndarray,
    path: Path,
    title: str = "Self-Attention Heatmap",
    labels: Sequence[str] | None = None,
) -> None:
    """Save a clean N x N attention matrix heatmap suitable for journal figures."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(matrix, cmap="viridis", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(title=title, xlabel="Key Token", ylabel="Query Token")
    if labels is not None and len(labels) == matrix.shape[0]:
        ticks = np.arange(len(labels))
        ax.set_xticks(ticks, labels=labels, rotation=90, fontsize=7)
        ax.set_yticks(ticks, labels=labels, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_signal_with_importance(
    signal: np.ndarray,
    importance: np.ndarray,
    path: Path,
    sampling_rate: float = 173.61,
    title: str = "EEG Signal with Attention Importance",
) -> None:
    """Overlay normalized patch importance onto a 1D Bonn EEG waveform."""
    path.parent.mkdir(parents=True, exist_ok=True)
    signal = np.asarray(signal).reshape(-1)
    importance = np.asarray(importance).reshape(-1)
    norm_imp = (importance - importance.min()) / max(importance.max() - importance.min(), 1e-8)
    upsampled = np.repeat(norm_imp, int(np.ceil(len(signal) / len(norm_imp))))[: len(signal)]
    t = np.arange(len(signal)) / sampling_rate

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(t, signal, color="#1f4e79", lw=0.9)
    ax1.fill_between(t, signal.min(), signal.max(), where=upsampled > 0.5, color="#e67e22", alpha=0.2, label="High attention")
    ax1.set(ylabel="Amplitude (norm.)", title=title)
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.25)

    patch_t = np.linspace(0, t[-1], len(importance))
    ax2.bar(patch_t, importance, width=(t[-1] / len(importance)) * 0.85, color="#c0392b", alpha=0.85)
    ax2.set(xlabel="Time (s)", ylabel="Weight")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_channel_importance(
    importance: np.ndarray,
    path: Path,
    channel_names: Sequence[str] | None = None,
    title: str = "EEG Channel Attention Importance",
) -> None:
    """Plot bar chart of channel importance weights (e.g., 23 CHB-MIT channels)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    importance = np.asarray(importance).reshape(-1)
    names = list(channel_names) if channel_names is not None else [f"Ch{i + 1}" for i in range(len(importance))]
    order = np.argsort(importance)

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.barh([names[i] for i in order], importance[order], color="#2a7b6f")
    ax.set(xlabel="Normalized Attention Weight", title=title)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
