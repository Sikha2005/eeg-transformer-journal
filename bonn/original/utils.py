"""Shared helpers: seeding, metrics, threshold selection, early stopping, plots."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(payload: Any, path: Path) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def f1_at_best_threshold(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    """Pick the decision threshold that maximises F1 (same rule as the CHB-MIT script)."""
    labels = np.asarray(labels, dtype=np.int64)
    best_threshold, best_f1 = 0.5, 0.0
    for threshold in np.unique(probabilities):
        score = f1_score(labels, probabilities >= threshold, zero_division=0)
        if score > best_f1:
            best_f1, best_threshold = float(score), float(threshold)
    return best_threshold, best_f1


def binary_metrics(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    predictions = (np.asarray(probabilities) >= threshold).astype(np.int64)
    both_classes = len(np.unique(labels)) == 2
    return {
        "threshold": float(threshold),
        "n_samples": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)) if both_classes else None,
        "cohen_kappa": float(cohen_kappa_score(labels, predictions)),
        # [[TN, FP], [FN, TP]] -- same layout as the CHB-MIT metrics JSON.
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


class EarlyStopping:
    """Stop when the monitored score stops improving.

    Primary score: validation F1 at its best threshold (as in the CHB-MIT run).
    Ties (common on Bonn, where F1 saturates at 1.0) are broken by lower
    validation loss so the checkpoint keeps improving in calibration.
    """

    def __init__(self, patience: int, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = -np.inf
        self.best_loss = np.inf
        self.stale_epochs = 0

    def step(self, score: float, loss: float) -> bool:
        """Return True when this epoch is a new best."""
        improved = score > self.best_score + self.min_delta or (
            abs(score - self.best_score) <= self.min_delta and loss < self.best_loss - 1e-6
        )
        if improved:
            self.best_score, self.best_loss, self.stale_epochs = score, loss, 0
        else:
            self.stale_epochs += 1
        return improved

    @property
    def should_stop(self) -> bool:
        return self.stale_epochs >= self.patience


def plot_confusion_matrix(matrix: list[list[int]], path: Path, title: str) -> None:
    matrix = np.asarray(matrix)
    figure, axis = plt.subplots(figsize=(5, 4.5))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    names = ["Non-seizure", "Seizure"]
    axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=names, yticklabels=names,
             xlabel="Predicted", ylabel="True", title=title)
    threshold = matrix.max() / 2 if matrix.size else 0
    for i in range(2):
        for j in range(2):
            axis.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=13,
                      color="white" if matrix[i, j] > threshold else "black")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_roc_curve(labels: np.ndarray, probabilities: np.ndarray, path: Path, title: str) -> None:
    figure, axis = plt.subplots(figsize=(5.5, 5))
    if len(np.unique(labels)) == 2:
        fpr, tpr, _ = roc_curve(labels, probabilities)
        auc = roc_auc_score(labels, probabilities)
        axis.plot(fpr, tpr, color="#b33b2e", lw=2, label=f"Transformer (AUC = {auc:.4f})")
    axis.plot([0, 1], [0, 1], color="grey", ls="--", lw=1, label="Chance")
    axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate",
             ylabel="True positive rate", title=title)
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_history(history: list[dict[str, float]], path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(epochs, [r["train_loss"] for r in history], label="Train")
    axes[0].plot(epochs, [r["val_loss"] for r in history], label="Validation")
    axes[0].set(title="BCE loss", xlabel="Epoch")
    axes[1].plot(epochs, [r["train_acc"] for r in history], label="Train")
    axes[1].plot(epochs, [r["val_acc"] for r in history], label="Validation")
    axes[1].set(title="Accuracy (threshold 0.5)", xlabel="Epoch")
    axes[2].plot(epochs, [r["val_f1"] for r in history], label="Val F1 (best threshold)")
    axes[2].plot(epochs, [r["val_auc"] for r in history], label="Val ROC-AUC")
    axes[2].set(title="Validation F1 / AUC", xlabel="Epoch")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
