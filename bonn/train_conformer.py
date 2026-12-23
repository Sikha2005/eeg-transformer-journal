"""Train & explain EEGJournalTransformer on the University of Bonn EEG dataset.

Reuses `bonn/original/dataset.py` and `bonn/original/utils.py` so splits and
metrics stay directly comparable to the baseline Transformer results.

Example:
    python bonn/train_conformer.py --data-dir "C:/path/to/bonn_eeg" --pooling attention
    python bonn/train_conformer.py --data-dir "C:/path/to/bonn_eeg" --pooling cls --stem-type conv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent / "original") not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "original"))

from dataset import TASKS, BonnSegmentDataset, ZScoreNormalizer, load_recordings, split_recordings
from models import (
    EEGJournalTransformer,
    JournalTransformerConfig,
    attention_rollout,
    count_parameters,
    plot_attention_heatmap,
    plot_signal_with_importance,
    select_best_f1_threshold,
    summarize_token_importance,
)
from utils import (
    SEED,
    EarlyStopping,
    binary_metrics,
    get_device,
    plot_confusion_matrix,
    plot_history,
    plot_roc_curve,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True, help="Folder containing Bonn .txt files.")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/bonn_conformer"))
    p.add_argument("--task", choices=sorted(TASKS), default="abcd_vs_e")
    p.add_argument("--seed", type=int, default=SEED)
    # Data
    p.add_argument("--segment-length", type=int, default=1024)
    p.add_argument("--stride", type=int, default=None)
    p.add_argument("--normalization", choices=["global", "per_segment"], default="global")
    p.add_argument("--augment", action="store_true", help="Enable mild EEG time-shift, noise, and scale augmentation.")
    # Architecture / Ablation switches
    p.add_argument("--patch-size", type=int, default=32)
    p.add_argument("--stem-type", choices=["conv", "patch"], default="conv")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--dim-feedforward", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--attn-dropout", type=float, default=0.1)
    p.add_argument("--drop-path-rate", type=float, default=0.1)
    p.add_argument("--no-conv-module", action="store_true", help="Disable Conformer depthwise Conv module.")
    p.add_argument("--conv-kernel-size", type=int, default=7)
    p.add_argument("--no-macaron-ffn", action="store_true", help="Use single FFN instead of Macaron half-step FFNs.")
    p.add_argument("--norm-type", choices=["layernorm", "rmsnorm"], default="layernorm")
    p.add_argument("--positional-encoding", choices=["learnable", "sinusoidal", "none"], default="learnable")
    p.add_argument("--pooling", choices=["attention", "cls", "mean_max", "mean"], default="attention")
    # Optimization
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--xai-samples", type=int, default=4, help="Number of test samples to export XAI figures for.")
    return p.parse_args()


def augment_signals(signals: torch.Tensor) -> torch.Tensor:
    """Lightweight label-preserving 1D EEG augmentations."""
    shift = int(torch.randint(-16, 17, (1,)).item())
    if shift != 0:
        signals = torch.roll(signals, shifts=shift, dims=-1)
    scale = 1.0 + 0.05 * torch.randn(signals.size(0), 1, device=signals.device)
    noise = 0.02 * torch.randn_like(signals)
    return signals * scale + noise


def smooth_targets(labels: torch.Tensor, smoothing: float) -> torch.Tensor:
    if smoothing <= 0.0:
        return labels
    return labels * (1.0 - smoothing) + 0.5 * smoothing


@torch.inference_mode()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    labels, probs, total_loss = [], [], 0.0
    for signals, targets in loader:
        signals, targets = signals.to(device), targets.to(device)
        logits, _ = model(signals)
        total_loss += loss_fn(logits, targets).item()
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(targets.cpu().numpy())
    labels_arr = np.concatenate(labels)
    return labels_arr, np.concatenate(probs), total_loss / max(len(labels_arr), 1)


def export_xai_figures(
    model: EEGJournalTransformer,
    dataset: BonnSegmentDataset,
    output_dir: Path,
    device: torch.device,
    max_samples: int = 4,
) -> None:
    if max_samples <= 0 or len(dataset) == 0:
        return
    model.eval()
    xai_dir = output_dir / "xai"
    xai_dir.mkdir(parents=True, exist_ok=True)

    # Pick balanced seizure / non-seizure examples if available.
    pos = np.where(dataset.labels == 1)[0][: max_samples // 2 + max_samples % 2]
    neg = np.where(dataset.labels == 0)[0][: max_samples // 2]
    chosen = np.concatenate([pos, neg])[:max_samples]

    with torch.inference_mode():
        for idx in chosen:
            signal = torch.from_numpy(dataset.segments[idx]).unsqueeze(0).to(device)
            label = int(dataset.labels[idx])
            logits, _, xai = model(signal, return_attention=True)
            prob = float(torch.sigmoid(logits).item())
            importance = summarize_token_importance(xai)[0]
            rollout = attention_rollout(xai["layer_attns"])[0]
            rec = dataset.recordings[dataset.record_ids[idx]]
            stem = f"{rec.path.stem}_seg{int(dataset.positions[idx])}_y{label}_p{prob:.2f}"
            plot_signal_with_importance(
                dataset.segments[idx],
                importance,
                xai_dir / f"{stem}_importance.png",
                title=f"Bonn {rec.path.name} (true={label}, p={prob:.3f})",
            )
            plot_attention_heatmap(
                rollout,
                xai_dir / f"{stem}_rollout.png",
                title=f"Attention Rollout: {rec.path.name} (true={label}, p={prob:.3f})",
            )


def main() -> None:
    args = parse_args()
    stride = args.stride or args.segment_length
    set_seed(args.seed)
    device = get_device()
    args.output_dir.mkdir(parents=True, exist_ok=True)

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

    train_loader = DataLoader(
        datasets["train"], batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(datasets["validation"], batch_size=256, shuffle=False)
    test_loader = DataLoader(datasets["test"], batch_size=256, shuffle=False)

    cfg = JournalTransformerConfig(
        input_mode="signal_1d",
        segment_length=args.segment_length,
        patch_size=args.patch_size,
        stem_type=args.stem_type,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        attn_dropout=args.attn_dropout,
        drop_path_rate=args.drop_path_rate,
        use_conv_module=not args.no_conv_module,
        conv_kernel_size=args.conv_kernel_size,
        use_macaron_ffn=not args.no_macaron_ffn,
        norm_type=args.norm_type,
        positional_encoding=args.positional_encoding,
        pooling=args.pooling,
        num_classes=1,
    )
    model = EEGJournalTransformer(cfg).to(device)
    print(f"Device: {device} | Params: {count_parameters(model):,} | Config: {cfg.stem_type}+{cfg.pooling}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return float(epoch + 1) / float(max(args.warmup_epochs, 1))
        progress = float(epoch - args.warmup_epochs) / float(max(args.epochs - args.warmup_epochs, 1))
        return max(0.05, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loss_fn = nn.BCEWithLogitsLoss()
    stopper = EarlyStopping(patience=args.patience)
    ckpt_path = args.output_dir / "best_model.pth"
    history: list[dict[str, float]] = []
    best_thr, best_epoch = 0.5, 0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        total_loss, correct, seen = 0.0, 0, 0
        for signals, labels in train_loader:
            signals, labels = signals.to(device), labels.to(device)
            if args.augment:
                signals = augment_signals(signals)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(signals)
            loss = loss_fn(logits, smooth_targets(labels, args.label_smoothing))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += ((logits > 0).float() == labels).sum().item()
            seen += len(labels)
        scheduler.step()

        val_labels, val_probs, val_loss = predict(model, val_loader, device)
        thr, val_f1 = select_best_f1_threshold(val_labels, val_probs)
        val_half = binary_metrics(val_labels, val_probs, 0.5)
        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": total_loss / max(seen, 1),
            "train_acc": correct / max(seen, 1),
            "val_loss": val_loss,
            "val_acc": val_half["accuracy"],
            "val_f1": val_f1,
            "val_auc": val_half["roc_auc"],
            "val_threshold": thr,
            "seconds": time.time() - start,
        }
        history.append(row)
        is_best = stopper.step(val_f1, val_loss)
        if is_best:
            best_thr, best_epoch = thr, epoch
            torch.save({
                "model": model.state_dict(),
                "config": cfg.to_dict(),
                "epoch": epoch,
                "validation_threshold": thr,
                "validation_f1": val_f1,
                "validation_loss": val_loss,
                "normalization": normalizer.state_dict(),
            }, ckpt_path)
        print(
            f"Epoch {epoch:3d} | train {row['train_loss']:.4f}/{row['train_acc']:.4f} | "
            f"val loss {val_loss:.4f} F1 {val_f1:.4f} AUC {row['val_auc']:.4f} thr {thr:.3f}"
            f"{' *best*' if is_best else ''}"
        )
        if stopper.should_stop:
            break

    with (args.output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    plot_history(history, args.output_dir / "training_curves.png")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_labels, test_probs, test_loss = predict(model, test_loader, device)
    seg_metrics = binary_metrics(test_labels, test_probs, best_thr)
    seg_metrics["loss"] = test_loss
    results = {
        "best_epoch": best_epoch,
        "validation_f1": ckpt["validation_f1"],
        "decision_threshold": best_thr,
        "config": cfg.to_dict(),
        "test_segment_level": seg_metrics,
        "test_segment_level_0.5": binary_metrics(test_labels, test_probs, 0.5),
        "params": count_parameters(model),
    }
    save_json(results, args.output_dir / "run_summary.json")
    plot_confusion_matrix(seg_metrics["confusion_matrix"], args.output_dir / "confusion_matrix.png",
                          f"Bonn Conformer CM (thr={best_thr:.3f})")
    plot_roc_curve(test_labels, test_probs, args.output_dir / "roc_curve.png", "Bonn Conformer ROC")
    export_xai_figures(model, datasets["test"], args.output_dir, device, max_samples=args.xai_samples)
    print(f"\nSaved results and XAI figures to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
