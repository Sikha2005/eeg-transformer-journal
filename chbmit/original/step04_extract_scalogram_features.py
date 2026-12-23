#!/usr/bin/env python3
"""Extract Morlet scalogram features from all selected EEG windows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pywt
import pandas as pd

SAMPLING_RATE = 256
SCALES = 32
CHANNELS = 23
WINDOW_SIZE = SAMPLING_RATE * 4


def scalogram_token(window: np.ndarray) -> np.ndarray:
    scales = np.arange(1, SCALES + 1)
    token_features = []
    for channel in window:
        coefficients, _ = pywt.cwt(channel, scales, "morl", sampling_period=1.0 / SAMPLING_RATE)
        power = np.abs(coefficients) ** 2
        token_features.append(np.mean(power, axis=1))
    return np.stack(token_features, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-root", type=Path, default=Path(__file__).resolve().parent / "chbmit_scalogram" / "windows")
    parser.add_argument("--balanced-manifest", type=Path, default=Path(__file__).resolve().parent / "chbmit_scalogram" / "split_dataset" / "train_balanced.csv")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parent / "chbmit_scalogram" / "scalogram_features")
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    balanced = pd.read_csv(args.balanced_manifest)
    required_columns = {"window_path", "label", "patient", "edf_file", "window_index"}
    missing_columns = required_columns - set(balanced.columns)
    if missing_columns:
        raise ValueError(f"Balanced manifest is missing columns: {sorted(missing_columns)}")

    seizure_count = int((balanced.label == 1).sum())
    non_seizure_count = int((balanced.label == 0).sum())
    if seizure_count != 489 or non_seizure_count != 734:
        raise ValueError(
            f"Expected 489 seizure and 734 non-seizure balanced windows, "
            f"found {seizure_count} and {non_seizure_count}."
        )

    x = []
    y = []
    for row_number, row in balanced.iterrows():
        window_path = Path(row.window_path)
        if not window_path.is_absolute():
            window_path = Path(__file__).resolve().parent / window_path
        window = np.load(window_path, allow_pickle=False)
        if window.ndim != 2 or window.shape[1] != WINDOW_SIZE:
            raise ValueError(
                f"Unexpected window shape for {window_path}: {window.shape}; expected (channels, {WINDOW_SIZE})"
            )
        if window.shape[0] < CHANNELS:
            raise ValueError(
                f"Window {window_path} has {window.shape[0]} channels; at least {CHANNELS} are required."
            )
        window = window[:CHANNELS]
        x.append(scalogram_token(window))
        y.append(int(row.label))

    x_array = np.asarray(x, dtype=np.float32)
    y_array = np.asarray(y, dtype=np.float32)
    if x_array.shape != (len(balanced), CHANNELS, SCALES):
        raise RuntimeError(
            f"Unexpected feature shape {x_array.shape}; expected {(len(balanced), CHANNELS, SCALES)}."
        )
    np.save(args.output_root / "balanced_train_X.npy", x_array, allow_pickle=False)
    np.save(args.output_root / "balanced_train_y.npy", y_array, allow_pickle=False)
    selected_metadata = balanced[["patient", "edf_file", "window_index", "label"]].copy()
    selected_metadata.to_csv(args.output_root / "balanced_train_metadata.csv", index=False)
    summary = {
        "total_windows": int(len(x_array)),
        "seizure_windows": int((y_array == 1).sum()),
        "non_seizure_windows": int((y_array == 0).sum()),
        "feature_shape": list(x_array.shape),
        "feature_dtype": str(x_array.dtype),
    }
    (args.output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"balanced_train: {len(x_array)} windows, shape={x_array.shape}")
    print(f"seizure={int((y_array == 1).sum())}, non_seizure={int((y_array == 0).sum())}")


if __name__ == "__main__":
    main()
