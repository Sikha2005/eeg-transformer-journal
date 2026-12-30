#!/usr/bin/env python3
"""Step 3: Balance training windows only (default 1.5:1 non-seizure:seizure)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42


def parse_args() -> argparse.Namespace:
    pipeline_root = Path(__file__).resolve().parent / "chbmit_scalogram"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=pipeline_root / "split_dataset" / "windows" / "train_windows.csv",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=pipeline_root / "split_dataset" / "train_balanced.csv",
    )
    parser.add_argument(
        "--non-seizure-ratio",
        type=float,
        default=1.5,
        help="Non-seizure to seizure ratio (default 1.5 -> 60%% non-seizure / 40%% seizure).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.train_manifest.exists():
        raise FileNotFoundError(f"Missing train window manifest: {args.train_manifest}")
    if args.non_seizure_ratio <= 0:
        raise ValueError("--non-seizure-ratio must be positive.")

    train_df = pd.read_csv(args.train_manifest)
    seizure_df = train_df[train_df["label"] == 1].copy()
    non_seizure_df = train_df[train_df["label"] == 0].copy()

    if seizure_df.empty:
        raise RuntimeError("No seizure windows found in the training split.")

    target_non_seizure = int(np.ceil(len(seizure_df) * args.non_seizure_ratio))
    if len(non_seizure_df) < target_non_seizure:
        raise RuntimeError(
            f"Cannot reach ratio {args.non_seizure_ratio}:1 on training set: need "
            f"{target_non_seizure} non-seizure windows, found {len(non_seizure_df)}."
        )

    selected_non_seizure = non_seizure_df.sample(n=target_non_seizure, random_state=SEED)
    balanced_df = pd.concat([seizure_df, selected_non_seizure], ignore_index=True)
    balanced_df = balanced_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    balanced_df.to_csv(args.output_path, index=False)

    stats = {
        "total_train_windows": int(len(train_df)),
        "train_seizure_windows": int(len(seizure_df)),
        "train_non_seizure_windows": int(len(non_seizure_df)),
        "selected_non_seizure_windows": int(len(selected_non_seizure)),
        "balanced_train_windows": int(len(balanced_df)),
        "ratio_non_to_seizure": round(
            len(selected_non_seizure) / max(len(seizure_df), 1), 3
        ),
        "seed": SEED,
    }
    summary_path = args.output_path.parent / "train_balancing_summary.json"
    summary_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"Original train windows: {len(train_df)}")
    print(f"Seizure windows kept: {len(seizure_df)}")
    print(f"Non-seizure windows selected: {len(selected_non_seizure)}")
    print(f"Balanced train manifest saved to: {args.output_path}")


if __name__ == "__main__":
    main()
