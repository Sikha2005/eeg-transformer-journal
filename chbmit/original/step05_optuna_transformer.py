#!/usr/bin/env python3
"""Tune a Transformer encoder on Step 04 CHB-MIT scalogram features."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

try:
    import optuna
except ImportError as exc:
    raise SystemExit(
        "Optuna is required. Install it with `python -m pip install optuna`."
    ) from exc


ROOT = Path(__file__).resolve().parent
PIPELINE_ROOT = ROOT / "chbmit_scalogram"
FEATURE_ROOT = PIPELINE_ROOT / "scalogram_features"
OUTPUT_ROOT = PIPELINE_ROOT / "model_outputs" / "transformer"
TOKEN_DIM = 32
CHANNELS = 23
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=40, help="Number of Optuna trials (30-50).")
    parser.add_argument("--epochs", type=int, default=60, help="Maximum epochs per trial.")
    parser.add_argument("--patience", type=int, default=8, help="Early-stopping patience per trial.")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def prepare_step05_splits() -> None:
    """Use Step 05's saved split; create it with the identical seed if absent."""
    split_names = ("train", "validation", "test")
    split_files = [
        FEATURE_ROOT / f"{split}_{suffix}.npy"
        for split in split_names
        for suffix in ("X", "y")
    ]
    present = [path.exists() for path in split_files]
    if all(present):
        return
    if any(present):
        raise FileNotFoundError(
            "Step 05 split files are incomplete. Restore all train/validation/test "
            "feature and label arrays before running this script."
        )

    x_path = FEATURE_ROOT / "balanced_train_X.npy"
    y_path = FEATURE_ROOT / "balanced_train_y.npy"
    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            "Balanced Step 04 features are missing. Run step04_extract_scalogram_features.py first."
        )
    try:
        from sklearn.model_selection import train_test_split
    except ImportError as exc:
        raise SystemExit(
            "scikit-learn is required to recreate the Step 05 split. Install it with "
            "`python -m pip install scikit-learn`."
        ) from exc

    features = np.load(x_path, mmap_mode="r")
    labels = np.load(y_path, mmap_mode="r")
    if len(features) != len(labels):
        raise ValueError("Balanced Step 04 feature and label counts do not match.")
    x_train, x_temp, y_train, y_temp = train_test_split(
        features, labels, test_size=0.30, random_state=SEED, stratify=labels
    )
    x_validation, x_test, y_validation, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )
    for split, split_x, split_y in (
        ("train", x_train, y_train),
        ("validation", x_validation, y_validation),
        ("test", x_test, y_test),
    ):
        np.save(FEATURE_ROOT / f"{split}_X.npy", split_x.astype(np.float32), allow_pickle=False)
        np.save(FEATURE_ROOT / f"{split}_y.npy", split_y.astype(np.float32), allow_pickle=False)


def load_normalization() -> tuple[np.ndarray, np.ndarray]:
    normalization_path = FEATURE_ROOT / "normalization.npz"
    if normalization_path.exists():
        with np.load(normalization_path) as normalization:
            mean = np.asarray(normalization["mean"], dtype=np.float32)
            std = np.asarray(normalization["std"], dtype=np.float32)
    else:
        train_features = np.load(FEATURE_ROOT / "train_X.npy", mmap_mode="r")
        train_log = np.log10(np.maximum(np.asarray(train_features, dtype=np.float32), 1e-20))
        mean = train_log.mean(axis=0, keepdims=True)
        std = train_log.std(axis=0, keepdims=True)
        std[std < 1e-6] = 1.0
        np.savez(normalization_path, mean=mean, std=std)

    if mean.shape not in ((1, CHANNELS, TOKEN_DIM), (CHANNELS, TOKEN_DIM)):
        raise ValueError(f"Unexpected normalization mean shape: {mean.shape}.")
    if std.shape != mean.shape:
        raise ValueError("Normalization mean and standard deviation shapes do not match.")
    return mean.reshape(CHANNELS, TOKEN_DIM), std.reshape(CHANNELS, TOKEN_DIM)


class FeatureDataset(Dataset):
    def __init__(self, split: str, mean: np.ndarray, std: np.ndarray):
        self.features = np.load(FEATURE_ROOT / f"{split}_X.npy", mmap_mode="r")
        self.labels = np.load(FEATURE_ROOT / f"{split}_y.npy", mmap_mode="r")
        self.mean = mean
        self.std = std
        if len(self.features) != len(self.labels):
            raise ValueError(f"Feature and label counts do not match for {split}.")
        if self.features.ndim != 3 or self.features.shape[1:] != (CHANNELS, TOKEN_DIM):
            raise ValueError(
                f"Expected {split} features with shape (N, {CHANNELS}, {TOKEN_DIM}); "
                f"got {self.features.shape}."
            )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        features = np.array(self.features[index], dtype=np.float32, copy=True)
        features = np.log10(np.maximum(features, 1e-20))
        features = (features - self.mean) / self.std
        label = np.float32(self.labels[index])
        return torch.from_numpy(features), torch.tensor(label, dtype=torch.float32)


class TransformerEncoderClassifier(nn.Module):
    """Architecture-compatible with step05_train_transformer_encoder.py."""

    def __init__(
        self,
        token_dim: int = TOKEN_DIM,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead.")
        self.input_proj = nn.Linear(token_dim, d_model)
        self.position = nn.Parameter(torch.zeros(1, CHANNELS, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(
            self.input_proj(features) + self.position[:, : features.size(1)]
        )
        embedding = self.norm(encoded.mean(dim=1))
        return self.classifier(embedding).squeeze(-1), embedding


def f1_at_best_threshold(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    labels = np.asarray(labels, dtype=np.int64)
    thresholds = np.unique(probabilities)
    best_threshold = 0.5
    best_f1 = 0.0
    for threshold in thresholds:
        predictions = probabilities >= threshold
        true_positive = int(np.sum((labels == 1) & predictions))
        false_positive = int(np.sum((labels == 0) & predictions))
        false_negative = int(np.sum((labels == 1) & ~predictions))
        denominator = 2 * true_positive + false_positive + false_negative
        score = 2.0 * true_positive / denominator if denominator else 0.0
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)
    return best_threshold, best_f1


def evaluate_probabilities(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    with torch.inference_mode():
        for features, targets in loader:
            logits, _ = model(features.to(device, non_blocking=True))
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(targets.numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


def binary_metrics(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    predictions = probabilities >= threshold
    true_positive = int(np.sum((labels == 1) & predictions))
    true_negative = int(np.sum((labels == 0) & ~predictions))
    false_positive = int(np.sum((labels == 0) & predictions))
    false_negative = int(np.sum((labels == 1) & ~predictions))
    total = len(labels)
    accuracy = (true_positive + true_negative) / total if total else 0.0
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    actual_positive = true_positive + false_negative
    actual_negative = true_negative + false_positive
    predicted_positive = true_positive + false_positive
    predicted_negative = true_negative + false_negative
    expected_agreement = (
        actual_positive * predicted_positive + actual_negative * predicted_negative
    ) / (total * total) if total else 0.0
    kappa = (
        (accuracy - expected_agreement) / (1.0 - expected_agreement)
        if total and expected_agreement < 1.0
        else 0.0
    )

    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))
    roc_auc: float | None = None
    pr_auc: float | None = None
    if positives and negatives:
        order = np.argsort(probabilities, kind="mergesort")
        sorted_probabilities = probabilities[order]
        ranks = np.empty(total, dtype=np.float64)
        start = 0
        while start < total:
            end = start + 1
            while end < total and sorted_probabilities[end] == sorted_probabilities[start]:
                end += 1
            ranks[order[start:end]] = (start + 1 + end) / 2.0
            start = end
        roc_auc = float(
            (ranks[labels == 1].sum() - positives * (positives + 1) / 2)
            / (positives * negatives)
        )

        descending = np.argsort(-probabilities, kind="mergesort")
        sorted_labels = labels[descending]
        sorted_scores = probabilities[descending]
        cumulative_true_positive = np.cumsum(sorted_labels == 1)
        group_ends = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
        true_positive_at_end = cumulative_true_positive[group_ends]
        precision_at_end = true_positive_at_end / (np.flatnonzero(group_ends) + 1)
        pr_auc = float(
            np.sum(np.diff(np.r_[0.0, true_positive_at_end / positives]) * precision_at_end)
        )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "cohen_kappa": float(kappa),
        "confusion_matrix": [[true_negative, false_positive], [false_negative, true_positive]],
    }


def parameter_importances(study: optuna.Study) -> dict[str, float]:
    try:
        return optuna.importance.get_param_importances(study)
    except (ValueError, RuntimeError, ImportError):
        completed = [trial for trial in study.trials if trial.value is not None]
        if len(completed) < 2:
            return {}
        values = np.asarray([trial.value for trial in completed], dtype=np.float64)
        total_variance = float(np.var(values))
        if total_variance == 0.0:
            return {}
        importances: dict[str, float] = {}
        for name in study.best_trial.params:
            groups: dict[str, list[float]] = {}
            for trial in completed:
                if name in trial.params:
                    groups.setdefault(str(trial.params[name]), []).append(float(trial.value))
            between_variance = sum(
                len(group) * (float(np.mean(group)) - float(np.mean(values))) ** 2
                for group in groups.values()
            ) / len(values)
            importances[name] = between_variance / total_variance
        total_importance = sum(importances.values())
        return {
            name: value / total_importance
            for name, value in importances.items()
        } if total_importance else importances


def write_plots(study: optuna.Study) -> None:
    completed = [trial for trial in study.trials if trial.value is not None]
    values = [float(trial.value) for trial in completed]
    best_so_far = np.maximum.accumulate(values) if values else np.array([])

    figure, axis = plt.subplots(figsize=(9, 5))
    if values:
        axis.scatter(range(1, len(values) + 1), values, alpha=0.65, label="Trial F1")
        axis.plot(range(1, len(values) + 1), best_so_far, color="#b33b2e", label="Best so far")
    axis.set(title="Optuna Optimization History", xlabel="Completed trial", ylabel="Validation F1")
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(OUTPUT_ROOT / "optimization_history.png", dpi=160)
    plt.close(figure)

    importances = parameter_importances(study)
    figure, axis = plt.subplots(figsize=(9, 5))
    if importances:
        sorted_items = sorted(importances.items(), key=lambda item: item[1])
        axis.barh([item[0] for item in sorted_items], [item[1] for item in sorted_items], color="#397b72")
    else:
        axis.text(0.5, 0.5, "Not enough completed trials", ha="center", va="center")
        axis.set_yticks([])
    axis.set(title="Hyperparameter Importance", xlabel="Importance")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(OUTPUT_ROOT / "parameter_importance.png", dpi=160)
    plt.close(figure)


def write_trials_csv(study: optuna.Study) -> None:
    parameter_names = (
        "learning_rate", "batch_size", "d_model", "nhead", "num_layers",
        "dim_feedforward", "dropout", "weight_decay",
    )
    fieldnames = ["number", "state", "validation_f1", "duration_seconds", "best_epoch", *parameter_names]
    with (OUTPUT_ROOT / "optuna_results.csv").open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for trial in study.trials:
            row: dict[str, Any] = {
                "number": trial.number,
                "state": trial.state.name,
                "validation_f1": trial.value,
                "duration_seconds": trial.duration.total_seconds() if trial.duration else None,
                "best_epoch": trial.user_attrs.get("best_epoch"),
            }
            row.update(trial.params)
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    if not 30 <= args.trials <= 50:
        raise ValueError("--trials must be between 30 and 50.")
    if args.epochs < 1 or args.patience < 1 or args.num_workers < 0:
        raise ValueError("epochs and patience must be positive; num-workers cannot be negative.")

    prepare_step05_splits()
    mean, std = load_normalization()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})",
        flush=True,
    )

    datasets = {
        split: FeatureDataset(split, mean, std)
        for split in ("train", "validation", "test")
    }
    pin_memory = device.type == "cuda"
    validation_loader = DataLoader(
        datasets["validation"], batch_size=256, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_memory,
    )
    trial_states: dict[int, dict[str, Any]] = {}

    def objective(trial: optuna.Trial) -> float:
        d_model = trial.suggest_categorical("d_model", [32, 64, 96, 128])
        valid_heads = [head for head in (1, 2, 4, 8) if d_model % head == 0]
        parameters = {
            "learning_rate": trial.suggest_float("learning_rate", 1e-5, 3e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
            "d_model": d_model,
            "nhead": trial.suggest_categorical("nhead", valid_heads),
            "num_layers": trial.suggest_int("num_layers", 1, 4),
            "dim_feedforward": trial.suggest_categorical("dim_feedforward", [64, 128, 256, 512]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.5),
            "weight_decay": trial.suggest_float("weight_decay", 1e-7, 1e-2, log=True),
        }
        train_loader = DataLoader(
            datasets["train"], batch_size=parameters["batch_size"], shuffle=True,
            num_workers=args.num_workers, pin_memory=pin_memory,
            generator=torch.Generator().manual_seed(SEED + trial.number),
        )
        architecture = {
            "token_dim": TOKEN_DIM,
            "d_model": parameters["d_model"],
            "nhead": parameters["nhead"],
            "num_layers": parameters["num_layers"],
            "dim_feedforward": parameters["dim_feedforward"],
            "dropout": parameters["dropout"],
        }
        model = TransformerEncoderClassifier(**architecture).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=parameters["learning_rate"],
            weight_decay=parameters["weight_decay"],
        )
        loss_function = nn.BCEWithLogitsLoss()
        best_f1 = -1.0
        best_threshold = 0.5
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0

        for epoch in range(1, args.epochs + 1):
            model.train()
            for features, labels in train_loader:
                features = features.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model(features)
                loss = loss_function(logits, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            validation_labels, validation_probabilities = evaluate_probabilities(
                model, validation_loader, device
            )
            threshold, validation_f1 = f1_at_best_threshold(
                validation_labels, validation_probabilities
            )
            trial.report(validation_f1, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

            if validation_f1 > best_f1 + 1e-4:
                best_f1 = validation_f1
                best_threshold = threshold
                best_epoch = epoch
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    break

        if best_state is None:
            raise RuntimeError("Trial ended without a best model state.")
        trial.set_user_attr("best_epoch", best_epoch)
        trial_states[trial.number] = {
            "model": best_state,
            "architecture": architecture,
            "threshold": best_threshold,
            "validation_f1": float(best_f1),
            "epoch": best_epoch,
            "training_config": parameters,
        }
        print(
            f"Trial {trial.number}: validation_f1={best_f1:.4f}, "
            f"epoch={best_epoch}, params={parameters}",
            flush=True,
        )
        return float(best_f1)

    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=args.trials, show_progress_bar=True)

    if not study.best_trials or study.best_trial.number not in trial_states:
        raise RuntimeError("Optuna completed without retaining a best Transformer model.")
    best = trial_states[study.best_trial.number]
    checkpoint = {
        "model": best["model"],
        "architecture": best["architecture"],
        "epoch": best["epoch"],
        "validation_threshold": best["threshold"],
        "validation_f1": best["validation_f1"],
        "training_config": best["training_config"],
        "optuna_trial": study.best_trial.number,
    }
    checkpoint_path = OUTPUT_ROOT / "best_transformer_optuna.pth"
    torch.save(checkpoint, checkpoint_path)
    # The existing Step 06 extractor loads this conventional filename.
    torch.save(checkpoint, OUTPUT_ROOT / "best_model.pt")

    params_payload = {
        "best_trial": study.best_trial.number,
        "best_validation_f1": float(study.best_value),
        "validation_threshold": float(best["threshold"]),
        "best_params": study.best_trial.params,
        "architecture": best["architecture"],
    }
    (OUTPUT_ROOT / "best_params.json").write_text(
        json.dumps(params_payload, indent=2), encoding="utf-8"
    )
    write_trials_csv(study)
    write_plots(study)

    best_model = TransformerEncoderClassifier(**best["architecture"]).to(device)
    best_model.load_state_dict(best["model"])
    test_loader = DataLoader(
        datasets["test"], batch_size=256, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_memory,
    )
    test_labels, test_probabilities = evaluate_probabilities(best_model, test_loader, device)
    metrics = binary_metrics(test_labels, test_probabilities, best["threshold"])
    metrics.update({
        "best_validation_f1": float(study.best_value),
        "decision_threshold": float(best["threshold"]),
        "best_trial": study.best_trial.number,
        "best_epoch": int(best["epoch"]),
        "device": str(device),
    })
    (OUTPUT_ROOT / "optuna_test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print("\nBest Optuna parameters:")
    print(json.dumps(params_payload, indent=2))
    print("\nTest metrics:")
    for name in (
        "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
        "cohen_kappa", "confusion_matrix",
    ):
        print(f"{name}: {metrics[name]}")
    print(f"\nSaved checkpoint: {checkpoint_path}", flush=True)


if __name__ == "__main__":
    main()