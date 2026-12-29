"""Run `chbmit/train_conformer.py` across all LOPO folds and aggregate mean +/- std.

Example:
    python chbmit/run_lopo.py \
        --lopo-dir /path/to/chbmit_scalogram/lopo_folds \
        --output-dir outputs/chbmit_lopo_attention \
        --pooling attention --stem-type conv
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

METRIC_KEYS = (
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
    "cohen_kappa",
    "fp_per_hour",
    "fp_per_hour_smoothed",
    "macs_m",
    "latency_ms",
)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lopo-dir", type=Path, required=True, help="Output folder created by split_lopo.py.")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/chbmit_lopo"))
    return p.parse_known_args()


def main() -> None:
    args, extra_train_args = parse_args()
    fold_dirs = sorted(p for p in args.lopo_dir.glob("fold_*") if p.is_dir())
    if not fold_dirs:
        raise FileNotFoundError(f"No fold_* directories found under {args.lopo_dir}.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_script = Path(__file__).resolve().parent / "train_conformer.py"
    fold_results: list[dict] = []

    for fold_dir in fold_dirs:
        fold_name = fold_dir.name
        fold_out = args.output_dir / fold_name
        cmd = [
            sys.executable,
            str(train_script),
            "--feature-dir", str(fold_dir),
            "--output-dir", str(fold_out),
            *extra_train_args,
        ]
        print(f"\n=== Running {fold_name} ===")
        subprocess.run(cmd, check=True)
        metrics = json.loads((fold_out / "test_metrics.json").read_text(encoding="utf-8"))
        metrics["fold"] = fold_name
        fold_results.append(metrics)

    aggregate: dict[str, dict[str, float | None]] = {}
    for key in METRIC_KEYS:
        vals = [r[key] for r in fold_results if r.get(key) is not None]
        if vals:
            aggregate[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "n_folds": len(vals),
            }
        else:
            aggregate[key] = {"mean": None, "std": None, "n_folds": 0}

    summary = {"n_folds": len(fold_results), "aggregate": aggregate, "folds": fold_results}
    half_keys = ("accuracy", "precision", "recall", "specificity", "f1", "cohen_kappa", "fp_per_hour", "fp_per_hour_smoothed")
    if all("at_threshold_0_5" in r for r in fold_results):
        agg_half = {}
        for key in half_keys:
            vals = [r["at_threshold_0_5"][key] for r in fold_results if r["at_threshold_0_5"].get(key) is not None]
            agg_half[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n_folds": len(vals)} if vals else None
        summary["aggregate_at_0_5"] = agg_half
    out_path = args.output_dir / "lopo_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== LOPO Summary (mean +/- std) ===")
    for key, stats in aggregate.items():
        if stats["mean"] is not None:
            print(f"  {key:>12}: {stats['mean']:.4f} +/- {stats['std']:.4f} (n={stats['n_folds']})")
    print(f"Saved aggregate summary to {out_path.resolve()}")


if __name__ == "__main__":
    main()
