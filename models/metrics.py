"""Calibration, threshold selection, clinical FP/hr, and complexity helpers."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn


def select_best_f1_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    tie_target: float = 0.5,
) -> tuple[float, float]:
    """Select the F1-maximizing threshold using midpoints between unique scores.

    Unlike scanning raw unique probability values (which picks the *lowest*
    positive edge when F1 saturates at 1.0, e.g., 0.971 or 0.998), midpoint
    candidates sit inside the separating margin and ties are broken by choosing
    the candidate closest to `tie_target` (default 0.5).
    """
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if labels.size == 0:
        return float(tie_target), 0.0

    uniq = np.unique(probs)
    if uniq.size == 1:
        score = float(f1_score(labels, probs >= uniq[0], zero_division=0))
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


def compute_specificity(labels: np.ndarray, predictions: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.asarray(predictions, dtype=np.int64)
    tn = int(np.sum((labels == 0) & (preds == 0)))
    fp = int(np.sum((labels == 0) & (preds == 1)))
    return float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0


def compute_fp_per_hour(
    labels: np.ndarray,
    predictions: np.ndarray,
    stride_seconds: float = 2.0,
    smooth_k: int = 3,
    smooth_m: int = 5,
    refractory_windows: int = 15,
) -> dict[str, Any]:
    """Compute raw window-level FP/hr and k-of-m smoothed false-alarm events/hr.

    Args:
        labels: binary ground-truth labels (0=non-seizure, 1=seizure).
        predictions: binary predicted labels in {0, 1}.
        stride_seconds: step between consecutive windows (2.0 s for 4 s @ 50% overlap).
        smooth_k: minimum positives inside `smooth_m` consecutive windows to fire an alarm.
        smooth_m: sliding-window length for alarm smoothing.
        refractory_windows: cooldown windows after an alarm event before counting another.
    """
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.asarray(predictions, dtype=np.int64)
    non_seizure_mask = labels == 0
    n_neg = int(non_seizure_mask.sum())
    neg_hours = (n_neg * stride_seconds) / 3600.0
    raw_fp = int(np.sum(non_seizure_mask & (preds == 1)))
    raw_fp_hr = float(raw_fp / neg_hours) if neg_hours > 0 else None

    # Contiguous k-of-m alarm events inside non-seizure regions (meaningful on ordered windows).
    smoothed_events = 0
    if len(preds) >= smooth_m and neg_hours > 0:
        cooldown = 0
        for idx in range(smooth_m - 1, len(preds)):
            if cooldown > 0:
                cooldown -= 1
                continue
            window_slice = preds[idx - smooth_m + 1 : idx + 1]
            truth_slice = labels[idx - smooth_m + 1 : idx + 1]
            if int(window_slice.sum()) >= smooth_k and int(truth_slice.sum()) == 0:
                smoothed_events += 1
                cooldown = refractory_windows

    smoothed_fp_hr = float(smoothed_events / neg_hours) if neg_hours > 0 else None
    return {
        "stride_seconds": float(stride_seconds),
        "non_seizure_windows": n_neg,
        "non_seizure_hours": float(neg_hours),
        "raw_false_positives": raw_fp,
        "fp_per_hour": raw_fp_hr,
        "smoothed_false_alarms": smoothed_events,
        "fp_per_hour_smoothed": smoothed_fp_hr,
    }


def benchmark_macs_and_latency(
    model: nn.Module,
    sample_input: torch.Tensor,
    warmup: int = 10,
    iters: int = 100,
) -> dict[str, float]:
    """Measure forward MACs (millions) and single-sample inference latency (ms)."""
    total_macs = 0
    handles = []

    def linear_hook(mod: nn.Linear, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        elems = inp[0].numel() // mod.in_features
        total_macs += elems * mod.in_features * mod.out_features

    def conv1d_hook(mod: nn.Conv1d, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        b, c_out, l_out = out.shape
        c_in_grp = mod.in_channels // mod.groups
        total_macs += b * c_out * l_out * c_in_grp * mod.kernel_size[0]

    def attn_hook(mod: nn.Module, inp: tuple[torch.Tensor, ...], out: Any) -> None:
        nonlocal total_macs
        b, n, d = inp[0].shape
        total_macs += 2 * b * n * n * d

    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(linear_hook))
        elif isinstance(mod, nn.Conv1d):
            handles.append(mod.register_forward_hook(conv1d_hook))
        elif mod.__class__.__name__ == "MultiHeadSelfAttention":
            handles.append(mod.register_forward_hook(attn_hook))

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            model(sample_input)
        for h in handles:
            h.remove()
        handles.clear()

        with torch.inference_mode():
            for _ in range(warmup):
                model(sample_input)
            if sample_input.device.type == "cuda":
                torch.cuda.synchronize(sample_input.device)
            t0 = time.perf_counter()
            for _ in range(iters):
                model(sample_input)
            if sample_input.device.type == "cuda":
                torch.cuda.synchronize(sample_input.device)
            t1 = time.perf_counter()
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    return {
        "macs_m": float(total_macs / 1e6),
        "latency_ms": float((t1 - t0) * 1000.0 / max(iters, 1)),
    }
