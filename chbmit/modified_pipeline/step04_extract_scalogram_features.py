#!/usr/bin/env python3
"""Step 4: Extract Morlet CWT scalogram features (23 x 32) from EEG windows.

Vectorized Morlet CWT matches pywt.cwt(channel, np.arange(1, 33), 'morl', 1/256)
mean power while using constant memory via chunked memmap writes.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
import torch
from scipy.fft import next_fast_len

SAMPLING_RATE = 256
SCALES = np.arange(1, 33)
NUM_SCALES = len(SCALES)
CHANNELS = 23
WINDOW_SIZE = SAMPLING_RATE * 4

_CWT_CACHE: dict[int, tuple[torch.Tensor, list[tuple[int, int, int, int]]]] = {}


def _get_morlet_bank(sig_len: int) -> tuple[torch.Tensor, list[tuple[int, int, int, int]]]:
    if sig_len in _CWT_CACHE:
        return _CWT_CACHE[sig_len]
    int_psi, x_grid = pywt.integrate_wavelet(pywt.ContinuousWavelet("morl"), precision=12)
    int_psi = int_psi.astype(np.float32)
    x_grid = x_grid.astype(np.float32)
    step = float(x_grid[1] - x_grid[0])

    raw_filters: list[tuple[int, np.ndarray]] = []
    for s in SCALES:
        j = np.arange(s * (x_grid[-1] - x_grid[0]) + 1) / (s * step)
        j = j.astype(int)
        if j[-1] >= int_psi.size:
            j = np.extract(j < int_psi.size, j)
        raw_filters.append((int(s), int_psi[j][::-1].copy()))

    max_m = max(len(f) for _, f in raw_filters)
    nfft = next_fast_len(sig_len + max_m - 1)
    wav_rfft = torch.zeros((NUM_SCALES, nfft // 2 + 1), dtype=torch.complex64)
    meta: list[tuple[int, int, int, int]] = []
    for si, (s, filt) in enumerate(raw_filters):
        m = len(filt)
        k = torch.zeros(nfft, dtype=torch.float32)
        k[:m] = torch.from_numpy(filt)
        wav_rfft[si] = torch.fft.rfft(k)
        conv_len = sig_len + m - 1
        coef_len = conv_len - 1
        d = (coef_len - sig_len) / 2.0
        meta.append((s, conv_len, math.floor(d), coef_len - math.ceil(d)))
    _CWT_CACHE[sig_len] = (wav_rfft, meta)
    return wav_rfft, meta


def scalogram_batch(windows: np.ndarray) -> np.ndarray:
    """Compute Morlet CWT mean power matching pywt.cwt -> shape (N, 23, 32)."""
    if windows.ndim != 3:
        raise ValueError(f"Expected (N, C, L) windows, got {windows.shape}")
    if len(windows) == 0:
        return np.empty((0, windows.shape[1], NUM_SCALES), dtype=np.float32)
    sig_len = windows.shape[-1]
    wav_rfft, meta = _get_morlet_bank(sig_len)
    nfft = (wav_rfft.shape[-1] - 1) * 2

    wt = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))
    x_fft = torch.fft.rfft(wt, n=nfft, dim=-1)
    conv = torch.fft.irfft(x_fft.unsqueeze(2) * wav_rfft.view(1, 1, NUM_SCALES, -1), n=nfft, dim=-1)

    feats = torch.empty((len(windows), windows.shape[1], NUM_SCALES), dtype=torch.float32)
    for si, (s, conv_len, sl_start, sl_end) in enumerate(meta):
        coef = -math.sqrt(s) * torch.diff(conv[:, :, si, :conv_len], dim=-1)
        coef = coef[:, :, sl_start:sl_end]
        feats[:, :, si] = (coef * coef).mean(dim=-1)
    return feats.numpy()


def extract_manifest_to_npy(
    manifest_path: Path,
    base_root: Path,
    x_out_path: Path,
    y_out_path: Path,
    meta_out_path: Path,
    chunk_size: int = 256,
) -> dict:
    """Load EEG windows in chunks, compute (23, 32) CWT scalograms, and save as .npy."""
    df = pd.read_csv(manifest_path)
    required = {"window_path", "label", "patient", "edf_file", "window_index"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{manifest_path} is missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{manifest_path} contains zero rows.")

    n_rows = len(df)
    x_out_path.parent.mkdir(parents=True, exist_ok=True)
    x_mmap = np.lib.format.open_memmap(
        x_out_path, mode="w+", dtype=np.float32, shape=(n_rows, CHANNELS, NUM_SCALES)
    )
    y_array = df["label"].to_numpy(dtype=np.float32)

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        batch_windows = []
        for win_str in df["window_path"].iloc[start:end]:
            win_path = Path(str(win_str))
            if not win_path.is_absolute():
                win_path = base_root / win_path
            window = np.load(win_path, allow_pickle=False)
            if window.ndim != 2 or window.shape[1] != WINDOW_SIZE:
                raise ValueError(
                    f"Unexpected window shape for {win_path}: {window.shape}; "
                    f"expected (channels, {WINDOW_SIZE})"
                )
            if window.shape[0] < CHANNELS:
                raise ValueError(
                    f"Window {win_path} has {window.shape[0]} channels; need {CHANNELS}."
                )
            batch_windows.append(window[:CHANNELS])
        x_mmap[start:end] = scalogram_batch(np.stack(batch_windows, axis=0))

    x_mmap.flush()
    del x_mmap
    np.save(y_out_path, y_array, allow_pickle=False)
    df[["patient", "edf_file", "window_index", "label"]].to_csv(
        meta_out_path, index=False
    )
    return {
        "total_windows": int(n_rows),
        "seizure_windows": int((y_array == 1).sum()),
        "non_seizure_windows": int((y_array == 0).sum()),
        "feature_shape": [int(n_rows), CHANNELS, NUM_SCALES],
        "feature_dtype": "float32",
    }


def parse_args() -> argparse.Namespace:
    this_dir = Path(__file__).resolve().parent
    pipeline_root = this_dir / "chbmit_scalogram"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--balanced-manifest",
        type=Path,
        default=pipeline_root / "split_dataset" / "train_balanced.csv",
    )
    parser.add_argument(
        "--split-windows-dir",
        type=Path,
        default=pipeline_root / "split_dataset" / "windows",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=pipeline_root / "scalogram_features",
    )
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument(
        "--balanced-only",
        action="store_true",
        help="Only extract balanced_train (skip validation_edf / test_edf).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    this_dir = Path(__file__).resolve().parent
    args.output_root.mkdir(parents=True, exist_ok=True)

    summary = {
        "balanced_train": extract_manifest_to_npy(
            args.balanced_manifest,
            this_dir,
            args.output_root / "balanced_train_X.npy",
            args.output_root / "balanced_train_y.npy",
            args.output_root / "balanced_train_metadata.csv",
            chunk_size=args.chunk_size,
        )
    }

    if not args.balanced_only:
        for split_name in ("validation", "test"):
            manifest_path = args.split_windows_dir / f"{split_name}_windows.csv"
            if manifest_path.exists():
                summary[f"{split_name}_edf"] = extract_manifest_to_npy(
                    manifest_path,
                    this_dir,
                    args.output_root / f"{split_name}_edf_X.npy",
                    args.output_root / f"{split_name}_edf_y.npy",
                    args.output_root / f"{split_name}_edf_metadata.csv",
                    chunk_size=args.chunk_size,
                )

    (args.output_root / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
