#!/usr/bin/env python3
"""Train a Transformer encoder on cached CHB-MIT scalogram features."""
from __future__ import annotations

import json
import copy
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent
PIPELINE_ROOT = ROOT / "chbmit_scalogram"
FEATURE_ROOT = PIPELINE_ROOT / "scalogram_features"
OUTPUT_ROOT = PIPELINE_ROOT / "model_outputs" / "transformer"
TOKEN_DIM = 32
CHANNELS = 23


def prepare_feature_splits() -> None:
    balanced_x_path = FEATURE_ROOT / "balanced_train_X.npy"
    balanced_y_path = FEATURE_ROOT / "balanced_train_y.npy"
    if not balanced_x_path.exists() or not balanced_y_path.exists():
        raise FileNotFoundError(
            "Balanced training scalogram features are missing. Run step04_extract_scalogram_features.py first."
        )

    X = np.load(balanced_x_path, mmap_mode="r")
    y = np.load(balanced_y_path, mmap_mode="r")
    if len(X) != len(y):
        raise ValueError(f"Balanced training features/labels mismatch: {len(X)} != {len(y)}")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp,
    )

    split_payload = {
        "train": (X_train, y_train),
        "validation": (X_val, y_val),
        "test": (X_test, y_test),
    }
    train_log = np.log10(np.maximum(np.asarray(X_train, dtype=np.float32), 1e-20))
    feature_mean = train_log.mean(axis=0, keepdims=True)
    feature_std = train_log.std(axis=0, keepdims=True)
    feature_std[feature_std < 1e-6] = 1.0
    np.savez(
        FEATURE_ROOT / "normalization.npz",
        mean=feature_mean.astype(np.float32),
        std=feature_std.astype(np.float32),
    )
    for split_name, (split_x, split_y) in split_payload.items():
        np.save(FEATURE_ROOT / f"{split_name}_X.npy", split_x.astype(np.float32, copy=False), allow_pickle=False)
        np.save(FEATURE_ROOT / f"{split_name}_y.npy", split_y.astype(np.float32, copy=False), allow_pickle=False)

    print(
        f"Prepared 70/15/15 feature split from balanced training windows: "
        f"train={len(X_train)}, validation={len(X_val)}, test={len(X_test)}",
        flush=True,
    )


class FeatureDataset(Dataset):
    def __init__(self, split: str, feature_mean: np.ndarray, feature_std: np.ndarray):
        self.features = np.load(FEATURE_ROOT / f"{split}_X.npy", mmap_mode="r")
        self.labels = np.load(FEATURE_ROOT / f"{split}_y.npy", mmap_mode="r")
        self.feature_mean = feature_mean
        self.feature_std = feature_std
        if len(self.features) != len(self.labels):
            raise ValueError(f"Feature/label count mismatch for {split}.")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        x = np.array(self.features[index], dtype=np.float32, copy=True)
        x = np.log10(np.maximum(x, 1e-20))
        x = (x - self.feature_mean[0]) / self.feature_std[0]
        y = np.float32(self.labels[index])
        return torch.from_numpy(x), torch.tensor(y)


class TransformerEncoderClassifier(nn.Module):
    def __init__(self, token_dim: int = TOKEN_DIM, d_model: int = 64, nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(token_dim, d_model)
        self.position = nn.Parameter(torch.zeros(1, CHANNELS, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor):
        encoded = self.encoder(self.input_proj(x) + self.position[:, : x.size(1)])
        embedding = self.norm(encoded.mean(dim=1))
        return self.classifier(embedding).squeeze(-1), embedding

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self(x)[1]


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    labels, probabilities = [], []
    losses = []
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    with torch.inference_mode():
        for features, targets in loader:
            logits, _ = model(features.to(device, non_blocking=True))
            losses.extend(loss_fn(logits, targets.to(device, non_blocking=True)).cpu().numpy())
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(targets.numpy())
    return np.concatenate(labels), np.concatenate(probabilities), float(np.mean(losses))


def best_f1_threshold(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    if thresholds.size == 0:
        return 0.5, 0.0
    f1_values = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    best_index = int(np.argmax(f1_values))
    return float(thresholds[best_index]), float(f1_values[best_index])


def main() -> None:
    if not (FEATURE_ROOT / "balanced_train_X.npy").exists():
        raise FileNotFoundError(
            "Missing balanced_train feature arrays. Run step04_extract_scalogram_features.py first."
        )

    prepare_feature_splits()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    normalization = np.load(FEATURE_ROOT / "normalization.npz")
    feature_mean = normalization["mean"]
    feature_std = normalization["std"]
    workers = 4
    loaders = {
        "train": DataLoader(FeatureDataset("train", feature_mean, feature_std), batch_size=128, shuffle=True, num_workers=workers, pin_memory=device.type == "cuda"),
        "validation": DataLoader(FeatureDataset("validation", feature_mean, feature_std), batch_size=256, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda"),
        "test": DataLoader(FeatureDataset("test", feature_mean, feature_std), batch_size=256, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda"),
    }

    model = TransformerEncoderClassifier().to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    best_validation_loss, best_state, stale = float("inf"), None, 0
    history = []

    for epoch in range(1, 101):
        model.train()
        losses = []
        for features, labels in loaders["train"]:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(features)
            loss = loss_fn(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(loss.item())

        val_y, val_prob, val_loss = evaluate(model, loaders["validation"], device)
        val_threshold, val_f1 = best_f1_threshold(val_y, val_prob)
        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "validation_loss": val_loss,
            "validation_f1": val_f1,
            "validation_threshold": val_threshold,
        })
        print(
            f"Epoch {epoch}/100: train_loss={np.mean(losses):.4f}, "
            f"val_loss={val_loss:.4f}, val_f1={val_f1:.4f}, threshold={val_threshold:.4f}",
            flush=True,
        )

        if val_loss < best_validation_loss - 1e-4:
            best_validation_loss, stale = val_loss, 0
            best_state = {
                "model": copy.deepcopy(model.state_dict()),
                "architecture": {"token_dim": TOKEN_DIM, "d_model": 64, "nhead": 4, "num_layers": 2, "dropout": 0.1},
                "epoch": epoch,
                "validation_threshold": val_threshold,
            }
            OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, OUTPUT_ROOT / "best_model.pt")
        else:
            stale += 1
            if stale >= 12:
                print(f"Early stopping at epoch {epoch}.", flush=True)
                break

    if best_state is None:
        raise RuntimeError("Transformer training did not save a checkpoint.")

    model.load_state_dict(best_state["model"])
    val_y, val_prob, _ = evaluate(model, loaders["validation"], device)
    decision_threshold, validation_f1 = best_f1_threshold(val_y, val_prob)
    test_y, test_prob, _ = evaluate(model, loaders["test"], device)
    test_pred = test_prob >= decision_threshold
    metrics = {
        "accuracy": float(accuracy_score(test_y, test_pred)),
        "precision": float(precision_score(test_y, test_pred, zero_division=0)),
        "recall": float(recall_score(test_y, test_pred, zero_division=0)),
        "f1": float(f1_score(test_y, test_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(test_y, test_prob)) if np.unique(test_y).size == 2 else None,
        "best_validation_f1": validation_f1,
        "decision_threshold": decision_threshold,
        "best_validation_loss": float(best_validation_loss),
        "best_epoch": int(best_state["epoch"]),
        "history": history,
        "device": str(device),
    }
    (OUTPUT_ROOT / "performance_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()