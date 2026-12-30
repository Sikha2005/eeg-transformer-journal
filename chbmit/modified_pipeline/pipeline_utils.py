#!/usr/bin/env python3
"""Shared split, dataset, loss, metric, efficiency, and XAI helpers for Step 5."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

from modified_transformer import CANONICAL_CHANNELS, CHANNELS, TOKEN_DIM, count_parameters


class ScalogramDataset(Dataset):
    """Memory-mapped scalogram dataset applying log10 and training-fold z-score."""

    def __init__(self, x_path: Path, y_path: Path, mean: np.ndarray, std: np.ndarray):
        self.features = np.load(x_path, mmap_mode="r")
        self.labels = np.load(y_path, mmap_mode="r")
        self.mean = mean.reshape(CHANNELS, TOKEN_DIM).astype(np.float32)
        self.std = std.reshape(CHANNELS, TOKEN_DIM).astype(np.float32)
        if len(self.features) != len(self.labels):
            raise ValueError(
                f"Feature/label length mismatch for {x_path}: "
                f"{len(self.features)} != {len(self.labels)}"
            )
        if self.features.ndim != 3 or self.features.shape[1:] != (CHANNELS, TOKEN_DIM):
            raise ValueError(
                f"Expected shape (N, {CHANNELS}, {TOKEN_DIM}) in {x_path}, "
                f"got {self.features.shape}"
            )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = np.array(self.features[index], dtype=np.float32, copy=True)
        x = np.log10(np.maximum(x, 1e-20))
        x = (x - self.mean) / self.std
        y = np.float32(self.labels[index])
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


def _compute_log_stats(x_path: Path, chunk_size: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    feats = np.load(x_path, mmap_mode="r")
    n_samples = len(feats)
    if n_samples == 0:
        raise ValueError(f"Empty array at {x_path}")

    running_sum = np.zeros((CHANNELS, TOKEN_DIM), dtype=np.float64)
    running_sq = np.zeros((CHANNELS, TOKEN_DIM), dtype=np.float64)
    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        block = np.log10(np.maximum(np.asarray(feats[start:end], dtype=np.float32), 1e-20))
        running_sum += block.sum(axis=0, dtype=np.float64)
        running_sq += np.square(block, dtype=np.float64).sum(axis=0)

    mean = running_sum / n_samples
    var = np.maximum(running_sq / n_samples - np.square(mean), 0.0)
    std = np.sqrt(var).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std


def prepare_splits_and_normalization(
    feature_root: Path,
    split_mode: str = "balanced_random",
    seed: int = 42,
) -> tuple[dict[str, tuple[Path, Path]], np.ndarray, np.ndarray]:
    """Prepare train/validation/test arrays and fit z-score stats on training only.

    split_mode:
      - 'balanced_random': mirrors original step05 by stratifying balanced_train (70/15/15).
      - 'edf_split': uses balanced_train for train and unseen Step 1 EDF validation/test sets.
    """
    balanced_x = feature_root / "balanced_train_X.npy"
    balanced_y = feature_root / "balanced_train_y.npy"
    if not balanced_x.exists() or not balanced_y.exists():
        raise FileNotFoundError(
            f"Missing balanced_train_X.npy / balanced_train_y.npy under {feature_root}. "
            "Run step04_extract_scalogram_features.py first."
        )

    if split_mode == "balanced_random":
        split_dir = feature_root / "splits_balanced"
        split_dir.mkdir(parents=True, exist_ok=True)
        paths = {
            split: (split_dir / f"{split}_X.npy", split_dir / f"{split}_y.npy")
            for split in ("train", "validation", "test")
        }
        norm_path = split_dir / "normalization.npz"

        if not all(x_p.exists() and y_p.exists() for x_p, y_p in paths.values()):
            feats = np.load(balanced_x, mmap_mode="r")
            labels = np.load(balanced_y, mmap_mode="r")
            x_train, x_temp, y_train, y_temp = train_test_split(
                feats, labels, test_size=0.30, random_state=seed, stratify=labels
            )
            x_val, x_test, y_val, y_test = train_test_split(
                x_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
            )
            for name, split_x, split_y in (
                ("train", x_train, y_train),
                ("validation", x_val, y_val),
                ("test", x_test, y_test),
            ):
                np.save(paths[name][0], np.asarray(split_x, dtype=np.float32), allow_pickle=False)
                np.save(paths[name][1], np.asarray(split_y, dtype=np.float32), allow_pickle=False)

        if norm_path.exists():
            with np.load(norm_path) as data:
                mean, std = data["mean"].astype(np.float32), data["std"].astype(np.float32)
        else:
            mean, std = _compute_log_stats(paths["train"][0])
            np.savez(norm_path, mean=mean, std=std)
        return paths, mean, std

    if split_mode == "edf_split":
        paths = {
            "train": (balanced_x, balanced_y),
            "validation": (feature_root / "validation_edf_X.npy", feature_root / "validation_edf_y.npy"),
            "test": (feature_root / "test_edf_X.npy", feature_root / "test_edf_y.npy"),
        }
        for name in ("validation", "test"):
            if not paths[name][0].exists() or not paths[name][1].exists():
                raise FileNotFoundError(
                    f"Missing {name}_edf_X.npy / {name}_edf_y.npy under {feature_root}. "
                    "Re-run step04_extract_scalogram_features.py without --balanced-only."
                )
        norm_path = feature_root / "normalization_edf.npz"
        if norm_path.exists():
            with np.load(norm_path) as data:
                mean, std = data["mean"].astype(np.float32), data["std"].astype(np.float32)
        else:
            mean, std = _compute_log_stats(balanced_x)
            np.savez(norm_path, mean=mean, std=std)
        return paths, mean, std

    raise ValueError(f"Unsupported split_mode={split_mode!r}; use 'balanced_random' or 'edf_split'.")


class FocalBCEWithLogitsLoss(nn.Module):
    """Binary Focal Loss with optional label smoothing."""

    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.label_smoothing > 0.0:
            targets_s = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        else:
            targets_s = targets
        bce = F.binary_cross_entropy_with_logits(logits, targets_s, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal_weight = (1.0 - pt).clamp(min=1e-6).pow(self.gamma)
        return (focal_weight * bce).mean()


def build_loss_fn(loss_type: str = "bce", label_smoothing: float = 0.0) -> nn.Module:
    if loss_type == "bce":
        if label_smoothing <= 0.0:
            return nn.BCEWithLogitsLoss()
        return FocalBCEWithLogitsLoss(gamma=0.0, label_smoothing=label_smoothing)
    if loss_type == "focal":
        return FocalBCEWithLogitsLoss(gamma=2.0, label_smoothing=label_smoothing)
    raise ValueError(f"Unsupported loss_type={loss_type!r}; choose 'bce' or 'focal'.")


def select_best_f1_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    tie_target: float = 0.5,
) -> tuple[float, float]:
    """Select F1-maximizing midpoint threshold, breaking ties closest to 0.5."""
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if labels.size == 0:
        return float(tie_target), 0.0

    uniq = np.unique(probs)
    if uniq.size == 1:
        score = float(f1_score(labels, probs >= tie_target, zero_division=0))
        return float(tie_target), score

    candidates = 0.5 * (uniq[:-1] + uniq[1:])
    scores = np.array(
        [f1_score(labels, probs >= thr, zero_division=0) for thr in candidates],
        dtype=np.float64,
    )
    best_f1 = float(scores.max())
    tied = candidates[np.isclose(scores, best_f1, atol=1e-12)]
    best_thr = float(tied[np.argmin(np.abs(tied - tie_target))])
    return best_thr, best_f1


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Run inference and aggregate mean XAI channel/spectral importance weights."""
    model.eval()
    labels_list: list[np.ndarray] = []
    probs_list: list[np.ndarray] = []
    ch_attn_pos: list[np.ndarray] = []
    ch_attn_all: list[np.ndarray] = []
    se_ch_all: list[np.ndarray] = []
    se_sp_all: list[np.ndarray] = []

    with torch.inference_mode():
        for features, targets in loader:
            logits, _, details = model(
                features.to(device, non_blocking=True), return_details=True
            )
            probs = torch.sigmoid(logits).cpu().numpy()
            lbl = targets.numpy()
            probs_list.append(probs)
            labels_list.append(lbl)

            if details.get("channel_attn") is not None:
                attn_np = details["channel_attn"].cpu().numpy()
                ch_attn_all.append(attn_np)
                pos_mask = lbl == 1
                if np.any(pos_mask):
                    ch_attn_pos.append(attn_np[pos_mask])
            if details.get("se_channel_scale") is not None:
                se_ch_all.append(details["se_channel_scale"].cpu().numpy())
            if details.get("se_spectral_scale") is not None:
                se_sp_all.append(details["se_spectral_scale"].cpu().numpy())

    xai: dict[str, np.ndarray] = {}
    if ch_attn_all:
        xai["channel_attn_all"] = np.concatenate(ch_attn_all, axis=0).mean(axis=0)
    if ch_attn_pos:
        xai["channel_attn_seizure"] = np.concatenate(ch_attn_pos, axis=0).mean(axis=0)
    if se_ch_all:
        xai["se_channel_scale"] = np.concatenate(se_ch_all, axis=0).mean(axis=0)
    if se_sp_all:
        xai["se_spectral_scale"] = np.concatenate(se_sp_all, axis=0).mean(axis=0)

    return np.concatenate(labels_list), np.concatenate(probs_list), xai


def compute_binary_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    stride_seconds: float = 2.0,
) -> dict[str, Any]:
    y_true = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    preds = (probs >= threshold).astype(np.int64)

    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    roc_auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else None
    pr_auc = (
        float(average_precision_score(y_true, probs))
        if len(np.unique(y_true)) == 2
        else None
    )

    neg_hours = (int((y_true == 0).sum()) * stride_seconds) / 3600.0
    fp_per_hour = float(fp / neg_hours) if neg_hours > 0 else None

    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "cohen_kappa": float(cohen_kappa_score(y_true, preds))
        if len(np.unique(y_true)) > 1
        else 0.0,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "fp_per_hour": fp_per_hour,
        "threshold": float(threshold),
    }


def benchmark_model_efficiency(
    model: nn.Module,
    sample_shape: tuple[int, int, int] = (1, CHANNELS, TOKEN_DIM),
    warmup: int = 10,
    iters: int = 80,
) -> dict[str, float]:
    """Measure trainable params, CPU MACs (millions), and single-window latency (ms)."""
    total_macs = 0
    handles = []

    def linear_hook(mod: nn.Linear, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        elems = inp[0].numel() // mod.in_features
        total_macs += elems * mod.in_features * mod.out_features

    def attn_hook(mod: nn.Module, inp: tuple[torch.Tensor, ...], out: Any) -> None:
        nonlocal total_macs
        b, n, d = inp[0].shape
        total_macs += 2 * b * n * n * d

    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(linear_hook))
        elif mod.__class__.__name__ == "ChannelMultiHeadSelfAttention":
            handles.append(mod.register_forward_hook(attn_hook))

    was_training = model.training
    cpu_model = model.to(torch.device("cpu"))
    cpu_model.eval()
    sample = torch.randn(*sample_shape)
    try:
        with torch.inference_mode():
            cpu_model(sample)
        macs_m = float(total_macs) / 1e6
    finally:
        for h in handles:
            h.remove()

    with torch.inference_mode():
        for _ in range(warmup):
            cpu_model(sample)
        t0 = time.perf_counter()
        for _ in range(iters):
            cpu_model(sample)
        latency_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    if was_training:
        cpu_model.train()

    return {
        "params": int(count_parameters(cpu_model)),
        "macs_m": round(macs_m, 4),
        "latency_ms": round(float(latency_ms), 4),
    }


def save_channel_attention_plot(
    xai: dict[str, np.ndarray],
    output_path: Path,
    title: str = "Learned Channel Attention Importance (Modified Transformer)",
) -> None:
    """Save a bar chart comparing seizure vs overall channel attention weights."""
    weights = xai.get("channel_attn_seizure", xai.get("channel_attn_all"))
    if weights is None or len(weights) != len(CANONICAL_CHANNELS):
        return
    order = np.argsort(weights)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(
        [CANONICAL_CHANNELS[i] for i in order],
        weights[order],
        color="#2a6f97",
    )
    ax.set(
        title=title,
        xlabel="Mean Attention Pooling Weight (alpha_c)",
        ylabel="CHB-MIT Bipolar Channel",
    )
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
