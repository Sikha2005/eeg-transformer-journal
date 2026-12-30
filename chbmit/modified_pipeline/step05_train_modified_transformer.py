#!/usr/bin/env python3
"""Step 5a: Direct training of the Modified Transformer Encoder (no Optuna)."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from modified_transformer import CHANNELS, TOKEN_DIM, ModifiedTransformerEncoderClassifier  # noqa: E402
from pipeline_utils import (  # noqa: E402
    ScalogramDataset,
    benchmark_model_efficiency,
    build_loss_fn,
    compute_binary_metrics,
    evaluate_model,
    prepare_splits_and_normalization,
    save_channel_attention_plot,
    select_best_f1_threshold,
)

SEED = 42


def parse_args() -> argparse.Namespace:
    pipeline_root = THIS_DIR / "chbmit_scalogram"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-root", type=Path, default=pipeline_root / "scalogram_features")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=pipeline_root / "model_outputs" / "modified_transformer_direct",
    )
    parser.add_argument(
        "--split-mode",
        choices=("balanced_random", "edf_split"),
        default="balanced_random",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dim-feedforward", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--drop-path", type=float, default=0.10)
    parser.add_argument("--norm-type", choices=("rmsnorm", "layernorm"), default="rmsnorm")
    parser.add_argument(
        "--ffn-type", choices=("swiglu", "geglu", "relu2", "gelu"), default="swiglu"
    )
    parser.add_argument("--pool-type", choices=("attn_pool", "mean"), default="attn_pool")
    parser.add_argument("--loss-type", choices=("bce", "focal"), default="bce")
    parser.add_argument("--sce-aux-weight", type=float, default=0.1)
    parser.add_argument("--no-se-gate", action="store_true")
    parser.add_argument("--no-rel-bias", action="store_true")
    parser.add_argument("--no-attn-temp", action="store_true")
    parser.add_argument("--no-sce-gate", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_root.mkdir(parents=True, exist_ok=True)

    paths, mean, std = prepare_splits_and_normalization(
        args.feature_root, split_mode=args.split_mode, seed=SEED
    )
    datasets = {
        name: ScalogramDataset(paths[name][0], paths[name][1], mean, std)
        for name in ("train", "validation", "test")
    }
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        datasets["train"],
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        datasets["validation"],
        batch_size=256,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        datasets["test"],
        batch_size=256,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    architecture = {
        "token_dim": TOKEN_DIM,
        "num_channels": CHANNELS,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_layers": args.num_layers,
        "dim_feedforward": args.dim_feedforward,
        "dropout": args.dropout,
        "drop_path": args.drop_path,
        "norm_type": args.norm_type,
        "ffn_type": args.ffn_type,
        "pool_type": args.pool_type,
        "use_se_gate": not args.no_se_gate,
        "use_rel_bias": not args.no_rel_bias,
        "use_attn_temp": not args.no_attn_temp,
        "use_sce_gate": not args.no_sce_gate,
    }
    model = ModifiedTransformerEncoderClassifier(**architecture).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )
    loss_fn = build_loss_fn(args.loss_type)

    best_f1 = -1.0
    best_threshold = 0.5
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for features, targets in train_loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits, _, details = model(features, return_details=True)
            loss = loss_fn(logits, targets)
            if args.sce_aux_weight > 0.0 and details.get("sce_channel_logits") is not None:
                aux_logit = details["sce_channel_logits"].mean(dim=1)
                loss = loss + args.sce_aux_weight * loss_fn(aux_logit, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        val_labels, val_probs, _ = evaluate_model(model, val_loader, device)
        thr, val_f1 = select_best_f1_threshold(val_labels, val_probs, tie_target=0.5)
        if val_f1 > best_f1 + 1e-4:
            best_f1 = val_f1
            best_threshold = thr
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    model.load_state_dict(best_state)
    test_labels, test_probs, test_xai = evaluate_model(model, test_loader, device)
    metrics_val_thr = compute_binary_metrics(test_labels, test_probs, best_threshold)
    metrics_fixed_05 = compute_binary_metrics(test_labels, test_probs, 0.5)
    efficiency = benchmark_model_efficiency(model)

    checkpoint = {
        "model": best_state,
        "model_class": "ModifiedTransformerEncoderClassifier",
        "architecture": architecture,
        "epoch": best_epoch,
        "validation_threshold": best_threshold,
        "validation_f1": best_f1,
        "split_mode": args.split_mode,
    }
    torch.save(checkpoint, args.output_root / "best_modified_transformer.pth")
    torch.save(checkpoint, args.output_root / "best_model.pt")
    save_channel_attention_plot(
        test_xai, args.output_root / "channel_attention_importance.png"
    )

    report = {
        "split_mode": args.split_mode,
        "best_epoch": best_epoch,
        "best_validation_f1": float(best_f1),
        "decision_threshold": float(best_threshold),
        "architecture": architecture,
        "efficiency": efficiency,
        "test_metrics_val_threshold": metrics_val_thr,
        "test_metrics_threshold_0.5": metrics_fixed_05,
        "device": str(device),
    }
    (args.output_root / "test_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
