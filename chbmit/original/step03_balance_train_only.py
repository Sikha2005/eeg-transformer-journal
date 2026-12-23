#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PIPELINE_ROOT = ROOT / "chbmit_scalogram"
TRAIN_MANIFEST = PIPELINE_ROOT / "split_dataset" / "windows" / "train_windows.csv"
BALANCED_TRAIN_PATH = PIPELINE_ROOT / "split_dataset" / "train_balanced.csv"


def main() -> None:
    if not TRAIN_MANIFEST.exists():
        raise FileNotFoundError(f"Missing train window manifest: {TRAIN_MANIFEST}")

    train_df = pd.read_csv(TRAIN_MANIFEST)
    seizure_df = train_df[train_df["label"] == 1].copy()
    non_seizure_df = train_df[train_df["label"] == 0].copy()

    if seizure_df.empty:
        raise RuntimeError("No seizure windows found in the training split.")
    target_non_seizure = int(np.ceil(len(seizure_df) * 1.5))
    if len(non_seizure_df) < target_non_seizure:
        raise RuntimeError(
            f"Cannot reach the 60/40 training ratio: need {target_non_seizure} "
            f"non-seizure windows, found {len(non_seizure_df)}."
        )
    selected_non_seizure = non_seizure_df.sample(n=target_non_seizure, random_state=42)

    balanced_df = pd.concat([seizure_df, selected_non_seizure], ignore_index=True)
    balanced_df = balanced_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    balanced_df.to_csv(BALANCED_TRAIN_PATH, index=False)

    stats = {
        "total_train_windows": int(len(train_df)),
        "train_seizure_windows": int(len(seizure_df)),
        "train_non_seizure_windows": int(len(non_seizure_df)),
        "selected_non_seizure_windows": int(len(selected_non_seizure)),
        "balanced_train_windows": int(len(balanced_df)),
        "ratio_non_to_seizure": round(len(selected_non_seizure) / max(len(seizure_df), 1), 3),
        "ratio_description": "60% non-seizure and 40% seizure on training set only",
    }
    (PIPELINE_ROOT / "split_dataset" / "train_balancing_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"Original train windows: {len(train_df)}")
    print(f"Seizure windows kept: {len(seizure_df)}")
    print(f"Non-seizure windows selected: {len(selected_non_seizure)}")
    print(f"Balanced train manifest saved to: {BALANCED_TRAIN_PATH}")


if __name__ == "__main__":
    main()
