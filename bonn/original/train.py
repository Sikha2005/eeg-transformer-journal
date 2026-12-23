"""Train the 1D Transformer Encoder on the University of Bonn EEG dataset, then test it.

Example:
    python train.py --data-dir "C:/path/to/bonn"            # A+B+C+D vs E (default)
    python train.py --data-dir ... --task a_vs_e --epochs 100

Defaults reproduce the best CHB-MIT Optuna configuration
(outputs/transformer/best_params.json) for a fair cross-dataset comparison.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import TASKS, BonnSegmentDataset, ZScoreNormalizer, load_recordings, split_recordings
from evaluate import evaluate_model, predict
from model import TransformerEncoderClassifier, count_parameters
from utils import (
    SEED,
    EarlyStopping,
    binary_metrics,
    f1_at_best_threshold,
    get_device,
    plot_history,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True, help="Folder containing the Bonn .txt files.")
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p.add_argument("--task", choices=sorted(TASKS), default="abcd_vs_e")
    p.add_argument("--seed", type=int, default=SEED)
    # Data
    p.add_argument("--segment-length", type=int, default=1024,
                   help="Samples per window (1024 ~ 5.9 s -> 32 tokens). Use 4096 for whole recordings.")
    p.add_argument("--stride", type=int, default=None,
                   help="Training window stride (default = segment length, no overlap). "
                        "Validation/test always use non-overlapping windows.")
    p.add_argument("--normalization", choices=["global", "per_segment"], default="global")
    # Architecture (CHB-MIT best_params.json)
    p.add_argument("--patch-size", type=int, default=32, help="= CHB-MIT token_dim.")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--nhead", type=int, default=2)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--dim-feedforward", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.15037769796942071)
    p.add_argument("--positional-encoding", choices=["learnable", "sinusoidal"], default="learnable")
    # Optimisation (CHB-MIT best_params.json + step05 training loop)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2.656583016251732e-4)
    p.add_argument("--weight-decay", type=float, default=6.494331504360498e-07)
    return p.parse_args()


def train_one_epoch(model, loader, optimizer, loss_function, device) -> tuple[float, float]:
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for signals, labels in loader:
        signals, labels = signals.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(signals)
        loss = loss_function(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += ((logits > 0).float() == labels).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


def main() -> None:
    args = parse_args()
    stride = args.stride or args.segment_length
    set_seed(args.seed)
    device = get_device()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    # ---- data -------------------------------------------------------------
    recordings = load_recordings(args.data_dir, args.task)
    splits = split_recordings(recordings, seed=args.seed)
    datasets = {
        "train": BonnSegmentDataset(splits["train"], args.segment_length, stride),
        "validation": BonnSegmentDataset(splits["validation"], args.segment_length, args.segment_length),
        "test": BonnSegmentDataset(splits["test"], args.segment_length, args.segment_length),
    }
    normalizer = ZScoreNormalizer(args.normalization).fit(datasets["train"].segments)
    for ds in datasets.values():
        ds.apply_normalizer(normalizer)
    for name, ds in datasets.items():
        print(f"  {name:>10}: {len(ds.recordings):3d} recordings -> {len(ds):5d} segments "
              f"({int(ds.labels.sum())} seizure)")
    save_json({name: sorted(r.path.name for r in recs) for name, recs in splits.items()},
              args.output_dir / "splits.json")

    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(datasets["validation"], batch_size=256, shuffle=False)

    # ---- model ------------------------------------------------------------
    architecture = {
        "segment_length": args.segment_length, "patch_size": args.patch_size,
        "d_model": args.d_model, "nhead": args.nhead, "num_layers": args.num_layers,
        "dim_feedforward": args.dim_feedforward, "dropout": args.dropout,
        "positional_encoding": args.positional_encoding,
    }
    model = TransformerEncoderClassifier(**architecture).to(device)
    print(f"Model: {count_parameters(model):,} trainable parameters, "
          f"{args.segment_length // args.patch_size} tokens/segment")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_function = nn.BCEWithLogitsLoss()
    stopper = EarlyStopping(patience=args.patience)

    data_config = {"task": args.task, "seed": args.seed, "segment_length": args.segment_length,
                   "stride": stride, "sampling_rate": 173.61}
    checkpoint_path = args.output_dir / "best_model.pth"
    history: list[dict[str, float]] = []
    best_threshold, best_epoch = 0.5, 0

    # ---- training loop ----------------------------------------------------
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, loss_function, device)
        val_labels, val_probs, val_loss = predict(model, val_loader, device)
        threshold, val_f1 = f1_at_best_threshold(val_labels, val_probs)
        val_at_half = binary_metrics(val_labels, val_probs, 0.5)
        row = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss,
               "val_acc": val_at_half["accuracy"], "val_f1": val_f1,
               "val_auc": val_at_half["roc_auc"], "val_threshold": threshold,
               "seconds": time.time() - start}
        history.append(row)

        is_best = stopper.step(val_f1, val_loss)
        if is_best:
            best_threshold, best_epoch = threshold, epoch
            torch.save({
                "model": model.state_dict(),
                "architecture": architecture,
                "epoch": epoch,
                "validation_threshold": threshold,
                "validation_f1": val_f1,
                "validation_loss": val_loss,
                "training_config": vars(args) | {"data_dir": str(args.data_dir),
                                                 "output_dir": str(args.output_dir)},
                "data_config": data_config,
                "normalization": normalizer.state_dict(),
                "splits": {name: [r.path.name for r in recs] for name, recs in splits.items()},
            }, checkpoint_path)
        print(f"Epoch {epoch:3d} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} F1 {val_f1:.4f} AUC {row['val_auc']:.4f} "
              f"thr {threshold:.3f} | {row['seconds']:.1f}s{'  *best*' if is_best else ''}")
        if stopper.should_stop:
            print(f"Early stopping: no improvement for {args.patience} epochs.")
            break

    with (args.output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    save_json(history, args.output_dir / "training_history.json")
    plot_history(history, args.output_dir / "training_curves.png")

    # ---- test -------------------------------------------------------------
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    print(f"\nBest epoch {best_epoch}: val F1 {checkpoint['validation_f1']:.4f}, "
          f"threshold {best_threshold:.4f}")
    results = evaluate_model(model, datasets["test"], best_threshold, args.output_dir, device)
    save_json({"best_epoch": best_epoch, "validation_f1": checkpoint["validation_f1"],
               "decision_threshold": best_threshold, "architecture": architecture,
               "data_config": data_config, "normalization": normalizer.state_dict(),
               "test": results, "device": str(device)},
              args.output_dir / "run_summary.json")
    print(f"\nAll outputs saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
