#!/usr/bin/env python3
"""Step 5b: Optuna optimization of the Modified Transformer Encoder (Figure 9 Step 5)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

try:
    import optuna
except ImportError as exc:
    raise SystemExit(
        "Optuna is required. Install it with `python -m pip install optuna`."
    ) from exc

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
        default=pipeline_root / "model_outputs" / "modified_transformer_optuna",
    )
    parser.add_argument(
        "--split-mode",
        choices=("balanced_random", "edf_split"),
        default="balanced_random",
        help="'balanced_random' reproduces original step05 split; 'edf_split' uses Step 1 EDF validation/test.",
    )
    parser.add_argument(
        "--search-mode",
        choices=("modified_fixed", "full_search", "baseline_original"),
        default="modified_fixed",
        help=(
            "'modified_fixed' keeps all proposed encoder upgrades active while tuning hyperparameters; "
            "'full_search' also tunes architectural switches; 'baseline_original' runs unmodified encoder."
        ),
    )
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def _sample_trial_config(trial: optuna.Trial, search_mode: str) -> dict[str, Any]:
    d_model = trial.suggest_categorical("d_model", [32, 64, 96, 128])
    valid_heads = [h for h in (1, 2, 4, 8) if d_model % h == 0]
    nhead = trial.suggest_categorical("nhead", valid_heads)

    params: dict[str, Any] = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 3e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
        "d_model": d_model,
        "nhead": nhead,
        "num_layers": trial.suggest_int("num_layers", 1, 4),
        "dim_feedforward": trial.suggest_categorical("dim_feedforward", [64, 128, 256, 512]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.45),
        "weight_decay": trial.suggest_float("weight_decay", 1e-7, 1e-2, log=True),
    }

    if search_mode == "baseline_original":
        params.update(
            {
                "drop_path": 0.0,
                "norm_type": "layernorm",
                "ffn_type": "gelu",
                "pool_type": "mean",
                "use_se_gate": False,
                "use_rel_bias": False,
                "use_attn_temp": False,
                "use_sce_gate": False,
                "loss_type": "bce",
                "sce_aux_weight": 0.0,
            }
        )
    elif search_mode == "modified_fixed":
        params.update(
            {
                "drop_path": trial.suggest_float("drop_path", 0.0, 0.25),
                "norm_type": "rmsnorm",
                "ffn_type": "swiglu",
                "pool_type": "attn_pool",
                "use_se_gate": True,
                "use_rel_bias": True,
                "use_attn_temp": True,
                "use_sce_gate": True,
                "loss_type": trial.suggest_categorical("loss_type", ["bce", "focal"]),
                "sce_aux_weight": trial.suggest_float("sce_aux_weight", 0.0, 0.2),
            }
        )
    else:  # full_search
        use_sce = trial.suggest_categorical("use_sce_gate", [True, False])
        params.update(
            {
                "drop_path": trial.suggest_float("drop_path", 0.0, 0.25),
                "norm_type": trial.suggest_categorical("norm_type", ["rmsnorm", "layernorm"]),
                "ffn_type": trial.suggest_categorical(
                    "ffn_type", ["swiglu", "geglu", "relu2", "gelu"]
                ),
                "pool_type": trial.suggest_categorical("pool_type", ["attn_pool", "mean"]),
                "use_se_gate": trial.suggest_categorical("use_se_gate", [True, False]),
                "use_rel_bias": trial.suggest_categorical("use_rel_bias", [True, False]),
                "use_attn_temp": trial.suggest_categorical("use_attn_temp", [True, False]),
                "use_sce_gate": use_sce,
                "loss_type": trial.suggest_categorical("loss_type", ["bce", "focal"]),
                "sce_aux_weight": trial.suggest_float("sce_aux_weight", 0.0, 0.2)
                if use_sce
                else 0.0,
            }
        )
    return params


def write_plots(study: optuna.Study, output_root: Path) -> None:
    completed = [t for t in study.trials if t.value is not None]
    values = [float(t.value) for t in completed]
    best_so_far = np.maximum.accumulate(values) if values else np.array([])

    fig, ax = plt.subplots(figsize=(9, 5))
    if values:
        ax.scatter(range(1, len(values) + 1), values, alpha=0.65, label="Trial Val F1")
        ax.plot(range(1, len(values) + 1), best_so_far, color="#b33b2e", label="Best so far")
    ax.set(
        title="Optuna Optimization History (Modified Transformer Encoder)",
        xlabel="Completed trial",
        ylabel="Validation F1",
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_root / "optimization_history.png", dpi=160)
    plt.close(fig)

    try:
        importances = optuna.importance.get_param_importances(study)
    except (ValueError, RuntimeError, ImportError):
        importances = {}

    fig, ax = plt.subplots(figsize=(9, 5))
    if importances:
        sorted_items = sorted(importances.items(), key=lambda item: item[1])
        ax.barh(
            [item[0] for item in sorted_items],
            [item[1] for item in sorted_items],
            color="#397b72",
        )
    else:
        ax.text(0.5, 0.5, "Not enough completed trials", ha="center", va="center")
        ax.set_yticks([])
    ax.set(title="Hyperparameter Importance", xlabel="Importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_root / "parameter_importance.png", dpi=160)
    plt.close(fig)


def write_trials_csv(study: optuna.Study, output_root: Path) -> None:
    param_keys = sorted(
        {key for trial in study.trials for key in trial.params}
    )
    fieldnames = [
        "number",
        "state",
        "validation_f1",
        "duration_seconds",
        "best_epoch",
        *param_keys,
    ]
    with (output_root / "optuna_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for trial in study.trials:
            row: dict[str, Any] = {
                "number": trial.number,
                "state": trial.state.name,
                "validation_f1": trial.value,
                "duration_seconds": trial.duration.total_seconds()
                if trial.duration
                else None,
                "best_epoch": trial.user_attrs.get("best_epoch"),
            }
            row.update(trial.params)
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    if args.trials < 1 or args.epochs < 1 or args.patience < 1 or args.num_workers < 0:
        raise ValueError("trials, epochs, and patience must be >= 1; num-workers >= 0.")

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_root.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {device} | split_mode={args.split_mode} | search_mode={args.search_mode}")

    paths, mean, std = prepare_splits_and_normalization(
        args.feature_root, split_mode=args.split_mode, seed=SEED
    )
    datasets = {
        split: ScalogramDataset(paths[split][0], paths[split][1], mean, std)
        for split in ("train", "validation", "test")
    }
    pin_memory = device.type == "cuda"
    val_loader = DataLoader(
        datasets["validation"],
        batch_size=256,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    trial_states: dict[int, dict[str, Any]] = {}

    def objective(trial: optuna.Trial) -> float:
        cfg = _sample_trial_config(trial, args.search_mode)
        train_loader = DataLoader(
            datasets["train"],
            batch_size=cfg["batch_size"],
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            generator=torch.Generator().manual_seed(SEED + trial.number),
        )
        architecture = {
            "token_dim": TOKEN_DIM,
            "num_channels": CHANNELS,
            "d_model": cfg["d_model"],
            "nhead": cfg["nhead"],
            "num_layers": cfg["num_layers"],
            "dim_feedforward": cfg["dim_feedforward"],
            "dropout": cfg["dropout"],
            "drop_path": cfg["drop_path"],
            "norm_type": cfg["norm_type"],
            "ffn_type": cfg["ffn_type"],
            "pool_type": cfg["pool_type"],
            "use_se_gate": cfg["use_se_gate"],
            "use_rel_bias": cfg["use_rel_bias"],
            "use_attn_temp": cfg["use_attn_temp"],
            "use_sce_gate": cfg["use_sce_gate"],
        }
        model = ModifiedTransformerEncoderClassifier(**architecture).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=cfg["learning_rate"] * 0.01
        )
        loss_fn = build_loss_fn(cfg["loss_type"])
        sce_aux_w = float(cfg["sce_aux_weight"])

        best_f1 = -1.0
        best_threshold = 0.5
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0

        for epoch in range(1, args.epochs + 1):
            model.train()
            for features, targets in train_loader:
                features = features.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits, _, details = model(features, return_details=True)
                loss = loss_fn(logits, targets)
                if sce_aux_w > 0.0 and details.get("sce_channel_logits") is not None:
                    aux_logit = details["sce_channel_logits"].mean(dim=1)
                    loss = loss + sce_aux_w * loss_fn(aux_logit, targets)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()

            val_labels, val_probs, _ = evaluate_model(model, val_loader, device)
            threshold, val_f1 = select_best_f1_threshold(val_labels, val_probs, tie_target=0.5)

            if val_f1 > best_f1 + 1e-4:
                best_f1 = val_f1
                best_threshold = threshold
                best_epoch = epoch
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
                stale_epochs = 0
            else:
                stale_epochs += 1

            trial.report(val_f1, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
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
            "training_config": cfg,
        }
        print(
            f"Trial {trial.number}: validation_f1={best_f1:.4f}, "
            f"epoch={best_epoch}, d={cfg['d_model']}, L={cfg['num_layers']}, H={cfg['nhead']}",
            flush=True,
        )
        return float(best_f1)

    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=args.trials, show_progress_bar=True)

    if not study.best_trials or study.best_trial.number not in trial_states:
        raise RuntimeError("Optuna completed without retaining a best Modified Transformer model.")
    best = trial_states[study.best_trial.number]
    checkpoint = {
        "model": best["model"],
        "model_class": "ModifiedTransformerEncoderClassifier",
        "architecture": best["architecture"],
        "epoch": best["epoch"],
        "validation_threshold": best["threshold"],
        "validation_f1": best["validation_f1"],
        "training_config": best["training_config"],
        "optuna_trial": study.best_trial.number,
        "split_mode": args.split_mode,
        "search_mode": args.search_mode,
    }
    checkpoint_path = args.output_root / "best_modified_transformer_optuna.pth"
    torch.save(checkpoint, checkpoint_path)
    torch.save(checkpoint, args.output_root / "best_model.pt")

    params_payload = {
        "best_trial": study.best_trial.number,
        "best_validation_f1": float(study.best_value),
        "validation_threshold": float(best["threshold"]),
        "best_params": study.best_trial.params,
        "architecture": best["architecture"],
        "split_mode": args.split_mode,
        "search_mode": args.search_mode,
    }
    (args.output_root / "best_params.json").write_text(
        json.dumps(params_payload, indent=2), encoding="utf-8"
    )
    write_trials_csv(study, args.output_root)
    write_plots(study, args.output_root)

    best_model = ModifiedTransformerEncoderClassifier(**best["architecture"]).to(device)
    best_model.load_state_dict(best["model"])
    test_loader = DataLoader(
        datasets["test"],
        batch_size=256,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_labels, test_probs, test_xai = evaluate_model(best_model, test_loader, device)
    metrics = compute_binary_metrics(test_labels, test_probs, best["threshold"])
    metrics_05 = compute_binary_metrics(test_labels, test_probs, 0.5)
    efficiency = benchmark_model_efficiency(best_model)

    save_channel_attention_plot(
        test_xai, args.output_root / "channel_attention_importance.png"
    )

    payload = {
        **metrics,
        "threshold_0.5_metrics": metrics_05,
        "efficiency": efficiency,
        "best_validation_f1": float(study.best_value),
        "decision_threshold": float(best["threshold"]),
        "best_trial": study.best_trial.number,
        "best_epoch": int(best["epoch"]),
        "split_mode": args.split_mode,
        "search_mode": args.search_mode,
        "device": str(device),
    }
    (args.output_root / "optuna_test_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    print("\nBest Optuna parameters:")
    print(json.dumps(params_payload, indent=2))
    print("\nTest metrics:")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved checkpoint: {checkpoint_path}", flush=True)


if __name__ == "__main__":
    main()
