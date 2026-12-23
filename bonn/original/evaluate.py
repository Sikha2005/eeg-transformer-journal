"""Evaluate a trained Bonn Transformer checkpoint on the held-out test split.

Usage (standalone):
    python evaluate.py --data-dir path/to/bonn --checkpoint outputs/best_model.pth
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import BonnSegmentDataset, ZScoreNormalizer, load_recordings, split_recordings
from model import TransformerEncoderClassifier
from utils import (
    binary_metrics,
    get_device,
    plot_confusion_matrix,
    plot_roc_curve,
    save_json,
)


@torch.inference_mode()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (labels, seizure probabilities, mean BCE loss)."""
    model.eval()
    loss_function = nn.BCEWithLogitsLoss(reduction="sum")
    labels, probabilities, total_loss = [], [], 0.0
    for signals, targets in loader:
        signals, targets = signals.to(device), targets.to(device)
        logits, _ = model(signals)
        total_loss += loss_function(logits, targets).item()
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(targets.cpu().numpy())
    labels_array = np.concatenate(labels)
    return labels_array, np.concatenate(probabilities), total_loss / max(len(labels_array), 1)


def recording_level(dataset: BonnSegmentDataset, probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate segment probabilities to one score per recording (mean)."""
    n = len(dataset.recordings)
    sums = np.bincount(dataset.record_ids, weights=probabilities, minlength=n)
    counts = np.bincount(dataset.record_ids, minlength=n)
    labels = np.array([r.label for r in dataset.recordings], dtype=np.int64)
    return labels, sums / counts


def evaluate_model(
    model: nn.Module,
    dataset: BonnSegmentDataset,
    threshold: float,
    output_dir: Path,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    labels, probabilities, test_loss = predict(model, loader, device)

    segment_metrics = binary_metrics(labels, probabilities, threshold)
    segment_metrics["loss"] = test_loss
    rec_labels, rec_probabilities = recording_level(dataset, probabilities)
    results = {
        "segment_level": segment_metrics,
        "segment_level_threshold_0.5": binary_metrics(labels, probabilities, 0.5),
        "recording_level": binary_metrics(rec_labels, rec_probabilities, threshold),
    }
    save_json(results, output_dir / "test_metrics.json")

    with (output_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "bonn_set", "segment_index", "true_label",
                         "seizure_probability", "predicted_label"])
        for i in range(len(dataset)):
            recording = dataset.recordings[dataset.record_ids[i]]
            writer.writerow([recording.path.name, recording.bonn_set, int(dataset.positions[i]),
                             int(labels[i]), f"{probabilities[i]:.6f}",
                             int(probabilities[i] >= threshold)])

    plot_confusion_matrix(segment_metrics["confusion_matrix"], output_dir / "confusion_matrix.png",
                          f"Bonn test confusion matrix (thr={threshold:.3f})")
    plot_roc_curve(labels, probabilities, output_dir / "roc_curve.png", "Bonn test ROC curve")

    print("\nTest metrics (segment level, validation-tuned threshold):")
    for name in ("accuracy", "precision", "recall", "f1", "roc_auc", "cohen_kappa", "confusion_matrix"):
        print(f"  {name:>16}: {segment_metrics[name]}")
    rec = results["recording_level"]
    print(f"Recording level: acc={rec['accuracy']:.4f} f1={rec['f1']:.4f} "
          f"auc={rec['roc_auc']} kappa={rec['cohen_kappa']:.4f}")
    return results


def load_checkpoint(path: Path, device: torch.device) -> tuple[TransformerEncoderClassifier, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = TransformerEncoderClassifier(**checkpoint["architecture"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/best_model.pth"))
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Defaults to the checkpoint's folder.")
    args = parser.parse_args()

    device = get_device()
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    data_cfg = checkpoint["data_config"]
    recordings = load_recordings(args.data_dir, data_cfg["task"])
    test_recordings = split_recordings(recordings, seed=data_cfg["seed"])["test"]
    if sorted(r.path.name for r in test_recordings) != sorted(checkpoint["splits"]["test"]):
        raise RuntimeError("Rebuilt test split differs from the one saved with the checkpoint; "
                           "is --data-dir the same dataset used for training?")

    # Test windows are always non-overlapping (stride = segment length), as in train.py.
    test_set = BonnSegmentDataset(test_recordings, data_cfg["segment_length"], data_cfg["segment_length"])
    test_set.apply_normalizer(ZScoreNormalizer(**checkpoint["normalization"]))
    evaluate_model(model, test_set, checkpoint["validation_threshold"],
                   args.output_dir or args.checkpoint.parent, device)


if __name__ == "__main__":
    main()
