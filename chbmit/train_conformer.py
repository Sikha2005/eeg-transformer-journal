"""Train & explain EEGJournalTransformer on CHB-MIT (N, 23, 32) scalogram features.

Compatible with existing Step 04/05 `.npy` splits (`train_X.npy`, `validation_X.npy`,
`test_X.npy`, and `normalization.npz`).

NOTE for journal reviewers:
  The original `step05_optuna_transformer.py` splits `balanced_train_X.npy` randomly
  by window. For publication, generate strictly patient-disjoint / Leave-One-Patient-Out
  (LOPO) splits before passing `--feature-dir`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
)
from torch import nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models import (
    EEGJournalTransformer,
    JournalTransformerConfig,
    attention_rollout,
    benchmark_macs_and_latency,
    compute_fp_per_hour,
    compute_specificity,
    count_parameters,
    plot_attention_heatmap,
    plot_channel_importance,
    select_best_f1_threshold,
    summarize_token_importance,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--feature-dir", type=Path, required=True, help="Folder with train/validation/test _X/_y.npy.")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/chbmit_conformer"))
    p.add_argument("--seed", type=int, default=42)
    # Architecture / Ablation switches
    p.add_argument("--compact", action="store_true",
                   help="Use lightweight 2-layer Conformer preset (d=64, H=4, L=2, FF=128).")
    p.add_argument("--stem-type", choices=["conv", "patch"], default="conv")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--dim-feedforward", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--attn-dropout", type=float, default=0.1)
    p.add_argument("--drop-path-rate", type=float, default=0.1)
    p.add_argument("--no-conv-module", action="store_true")
    p.add_argument("--conv-kernel-size", type=int, default=5)
    p.add_argument("--no-macaron-ffn", action="store_true")
    p.add_argument("--norm-type", choices=["layernorm", "rmsnorm"], default="layernorm")
    p.add_argument("--pooling", choices=["attention", "cls", "mean_max", "mean"], default="attention")
    # Evaluation / FP-per-hour & normalization settings
    p.add_argument("--norm-mode", choices=["global", "window"], default="global",
                   help="'global' uses training-cohort z-score; 'window' also standardizes each "
                        "(23, 32) log10 scalogram per window to remove unseen-patient baseline amplitude drift.")
    p.add_argument("--window-stride-sec", type=float, default=2.0,
                   help="Window stride in seconds (2.0 s for 4 s windows @ 50%% overlap).")
    p.add_argument("--smooth-k", type=int, default=3)
    p.add_argument("--smooth-m", type=int, default=5)
    # Optimization
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--pos-weight", type=float, default=1.0,
                   help="Positive-class BCE weight (>1 boosts recall on imbalanced training splits).")
    return p.parse_args()


class CHBMITScalogramDataset(Dataset):
    def __init__(self, feature_dir: Path, split: str, mean: np.ndarray, std: np.ndarray, norm_mode: str = "global"):
        self.features = np.load(feature_dir / f"{split}_X.npy", mmap_mode="r")
        self.labels = np.load(feature_dir / f"{split}_y.npy", mmap_mode="r")
        self.mean = mean
        self.std = std
        self.norm_mode = norm_mode

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = np.array(self.features[idx], dtype=np.float32, copy=True)
        x = np.log10(np.maximum(x, 1e-20))
        x = (x - self.mean) / self.std
        if self.norm_mode == "window":
            w_std = float(x.std()) or 1.0
            x = (x - float(x.mean())) / w_std
        return torch.from_numpy(x), torch.tensor(float(self.labels[idx]), dtype=torch.float32)


def load_or_compute_norm(feature_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    norm_path = feature_dir / "normalization.npz"
    if norm_path.exists():
        data = np.load(norm_path)
        mean, std = data["mean"].astype(np.float32), data["std"].astype(np.float32)
    else:
        train_x = np.load(feature_dir / "train_X.npy", mmap_mode="r")
        log_x = np.log10(np.maximum(np.asarray(train_x, dtype=np.float32), 1e-20))
        mean = log_x.mean(axis=0, keepdims=True)
        std = log_x.std(axis=0, keepdims=True)
        std[std < 1e-6] = 1.0
    if mean.ndim == 3:
        mean, std = mean[0], std[0]
    return mean, std


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels, probs = [], []
    for x, y in loader:
        logits, _ = model(x.to(device))
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(probs)


def main() -> None:
    args = parse_args()
    if args.compact:
        args.d_model = 64
        args.nhead = 4
        args.num_layers = 2
        args.dim_feedforward = 128
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mean, std = load_or_compute_norm(args.feature_dir)
    channels, token_dim = mean.shape
    datasets = {
        s: CHBMITScalogramDataset(args.feature_dir, s, mean, std, norm_mode=args.norm_mode)
        for s in ("train", "validation", "test")
    }
    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(datasets["validation"], batch_size=256, shuffle=False)
    test_loader = DataLoader(datasets["test"], batch_size=256, shuffle=False)

    cfg = JournalTransformerConfig(
        input_mode="tokens_2d",
        num_tokens=channels,
        token_dim=token_dim,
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
        pooling=args.pooling,
        num_classes=1,
    )
    model = EEGJournalTransformer(cfg).to(device)
    print(f"Device: {device} | Params: {count_parameters(model):,} | Channels: {channels}, TokenDim: {token_dim}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return float(epoch + 1) / float(max(args.warmup_epochs, 1))
        progress = float(epoch - args.warmup_epochs) / float(max(args.epochs - args.warmup_epochs, 1))
        return max(0.05, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    pos_w = torch.tensor([args.pos_weight], device=device) if args.pos_weight != 1.0 else None
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    best_f1, best_thr, best_epoch, stale = -1.0, 0.5, 0, 0
    ckpt_path = args.output_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            smooth_y = y * (1.0 - args.label_smoothing) + 0.5 * args.label_smoothing
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x)
            loss = loss_fn(logits, smooth_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        val_y, val_p = evaluate(model, val_loader, device)
        thr, val_f1 = select_best_f1_threshold(val_y, val_p)
        print(f"Epoch {epoch:3d} | val F1={val_f1:.4f} thr={thr:.3f}")
        if val_f1 > best_f1 + 1e-4:
            best_f1, best_thr, best_epoch, stale = val_f1, thr, epoch, 0
            torch.save({
                "model": model.state_dict(),
                "config": cfg.to_dict(),
                "epoch": epoch,
                "validation_f1": val_f1,
                "validation_threshold": thr,
                "norm_mode": args.norm_mode,
            }, ckpt_path)
        else:
            stale += 1
            if stale >= args.patience:
                break

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_y, test_p = evaluate(model, test_loader, device)
    pred = (test_p >= best_thr).astype(int)
    pred_half = (test_p >= 0.5).astype(int)
    fp_stats = compute_fp_per_hour(
        test_y, pred,
        stride_seconds=args.window_stride_sec,
        smooth_k=args.smooth_k,
        smooth_m=args.smooth_m,
    )
    fp_stats_half = compute_fp_per_hour(
        test_y, pred_half,
        stride_seconds=args.window_stride_sec,
        smooth_k=args.smooth_k,
        smooth_m=args.smooth_m,
    )
    complexity = benchmark_macs_and_latency(
        model, torch.zeros(1, channels, token_dim, device=device)
    )
    metrics = {
        "accuracy": float(accuracy_score(test_y, pred)),
        "precision": float(precision_score(test_y, pred, zero_division=0)),
        "recall": float(recall_score(test_y, pred, zero_division=0)),
        "specificity": compute_specificity(test_y, pred),
        "f1": float(f1_score(test_y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(test_y, test_p)) if len(np.unique(test_y)) == 2 else None,
        "cohen_kappa": float(cohen_kappa_score(test_y, pred)),
        "confusion_matrix": confusion_matrix(test_y, pred, labels=[0, 1]).tolist(),
        "fp_per_hour": fp_stats["fp_per_hour"],
        "fp_per_hour_smoothed": fp_stats["fp_per_hour_smoothed"],
        "fp_stats": fp_stats,
        "at_threshold_0_5": {
            "accuracy": float(accuracy_score(test_y, pred_half)),
            "precision": float(precision_score(test_y, pred_half, zero_division=0)),
            "recall": float(recall_score(test_y, pred_half, zero_division=0)),
            "specificity": compute_specificity(test_y, pred_half),
            "f1": float(f1_score(test_y, pred_half, zero_division=0)),
            "cohen_kappa": float(cohen_kappa_score(test_y, pred_half)),
            "confusion_matrix": confusion_matrix(test_y, pred_half, labels=[0, 1]).tolist(),
            "fp_per_hour": fp_stats_half["fp_per_hour"],
            "fp_per_hour_smoothed": fp_stats_half["fp_per_hour_smoothed"],
        },
        "best_epoch": best_epoch,
        "decision_threshold": best_thr,
        "norm_mode": args.norm_mode,
        "params": count_parameters(model),
        "macs_m": complexity["macs_m"],
        "latency_ms": complexity["latency_ms"],
        "device": str(device),
        "config": cfg.to_dict(),
    }
    (args.output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Export average seizure vs non-seizure channel importance & attention rollout for journal XAI.
    model.eval()
    seiz_imps, non_imps, seiz_rolls = [], [], []
    with torch.inference_mode():
        for x, y in test_loader:
            _, _, xai = model(x.to(device), return_attention=True)
            imps = summarize_token_importance(xai)
            rolls = attention_rollout(xai["layer_attns"])
            y_np = y.numpy()
            if (y_np == 1).any():
                seiz_imps.append(imps[y_np == 1])
                seiz_rolls.append(rolls[y_np == 1])
            if (y_np == 0).any():
                non_imps.append(imps[y_np == 0])

    xai_dir = args.output_dir / "xai"
    if seiz_imps:
        plot_channel_importance(np.concatenate(seiz_imps).mean(axis=0), xai_dir / "seizure_channel_importance.png",
                                title="Mean Seizure Channel Attention Importance (CHB-MIT)")
        plot_attention_heatmap(np.concatenate(seiz_rolls).mean(axis=0), xai_dir / "seizure_attention_rollout.png",
                               title="Mean Seizure Attention Rollout (CHB-MIT)")
    if non_imps:
        plot_channel_importance(np.concatenate(non_imps).mean(axis=0), xai_dir / "non_seizure_channel_importance.png",
                                title="Mean Non-Seizure Channel Attention Importance (CHB-MIT)")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
