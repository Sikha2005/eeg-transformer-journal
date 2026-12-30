"""Extract canonical 23-channel Morlet scalogram features from CHB-MIT EDFs.

Fixes two bugs found in the original step02_generate_4s_windows.py:
  1. Parses BOTH unnumbered ("Seizure Start Time:") and numbered
     ("Seizure 1 Start Time:") headers across chb01-chb11 (and chb09_08 typo).
  2. Picks the 23 canonical 10-20 bipolar channels by name in consistent order,
     avoiding chb11 dummy "-" channels and chb09 VNS channels.

Processes EDFs directly in memory (no hundreds of thousands of tiny .npy files)
and writes balanced_train_X.npy, balanced_train_y.npy, and
balanced_train_metadata.csv ready for chbmit/split_lopo.py.

Example:
    python chbmit/prepare_features.py --data-root D:\\chbmit_dataset --output-dir D:\\chbmit_features
"""
from __future__ import annotations

import argparse
import json
import math
import re
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pywt
import torch
from scipy.fft import next_fast_len

warnings.filterwarnings("ignore", message="Channel names are not unique", category=RuntimeWarning)

DEFAULT_PATIENTS = [f"chb{i:02d}" for i in range(1, 12) if i not in (4, 6)]
SAMPLING_RATE = 256
WINDOW_SECONDS = 4.0
OVERLAP = 0.50
WINDOW_SIZE = int(SAMPLING_RATE * WINDOW_SECONDS)
STRIDE = int(WINDOW_SIZE * (1.0 - OVERLAP))
SCALES = np.arange(1, 33)

# MNE appends -0 and -1 to the duplicate T8-P8 channel present in CHB-MIT EDFs.
CANONICAL_CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8-0", "P8-O2",
    "FZ-CZ", "CZ-PZ", "P7-T7", "T7-FT9",
    "FT9-FT10", "FT10-T8", "T8-P8-1",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, required=True, help="Root folder containing chb01..chb11.")
    p.add_argument("--output-dir", type=Path, required=True, help="Folder to write balanced_train_* files.")
    p.add_argument("--patients", nargs="+", default=DEFAULT_PATIENTS)
    p.add_argument("--non-seizure-ratio", type=float, default=1.5,
                   help="Ratio of sampled non-seizure windows to seizure windows per patient (default 1.5 -> 60/40).")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def parse_summary(summary_path: Path) -> dict[str, list[tuple[float, float]]]:
    """Parse both unnumbered and numbered seizure start/end annotations."""
    lines = summary_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    intervals: dict[str, list[tuple[float, float]]] = {}
    current_file: str | None = None
    pending_start: float | None = None

    for raw_line in lines:
        line = raw_line.strip()
        if line.startswith("File Name:"):
            current_file = line.split(":", 1)[1].strip().removesuffix(".edf")
            intervals.setdefault(current_file, [])
            pending_start = None
        elif current_file is not None:
            m_start = re.match(r"^Seizure(?:\s+\d+)?\s+Start Time:\s*([0-9]+(?:\.[0-9]+)?)", line)
            if m_start:
                pending_start = float(m_start.group(1))
                continue
            m_end = re.match(r"^Seizure(?:\s+\d+)?\s+End Time:\s*([0-9]+(?:\.[0-9]+)?)", line)
            if m_end and pending_start is not None:
                intervals[current_file].append((pending_start, float(m_end.group(1))))
                pending_start = None
    return intervals


def resolve_canonical_picks(ch_names: list[str]) -> list[int]:
    """Map CANONICAL_CHANNELS to EDF channel indices, ignoring '-' and 'VNS'."""
    name_to_idx = {name: idx for idx, name in enumerate(ch_names)}
    if all(ch in name_to_idx for ch in CANONICAL_CHANNELS):
        return [name_to_idx[ch] for ch in CANONICAL_CHANNELS]
    # Fallback: pick first 23 non-dummy, non-VNS/ECG bipolar EEG channels.
    bipolar = [
        idx for idx, name in enumerate(ch_names)
        if name != "-" and not name.startswith("-") and "-" in name
    ]
    if len(bipolar) < 23:
        raise ValueError(f"Expected >= 23 bipolar channels, found {len(bipolar)} in {ch_names}")
    return bipolar[:23]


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
    wav_rfft = torch.zeros((len(SCALES), nfft // 2 + 1), dtype=torch.complex64)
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


def scalogram_batch(windows: np.ndarray, chunk_size: int = 128) -> np.ndarray:
    """Exact vectorized Morlet scalogram mean power (N, 23, 32) matching pywt.cwt."""
    if windows.ndim != 3:
        raise ValueError(f"Expected (N, C, L) windows, got {windows.shape}")
    if len(windows) == 0:
        return np.empty((0, windows.shape[1], len(SCALES)), dtype=np.float32)
    sig_len = windows.shape[-1]
    wav_rfft, meta = _get_morlet_bank(sig_len)
    nfft = (wav_rfft.shape[-1] - 1) * 2
    feats = torch.empty((len(windows), windows.shape[1], len(SCALES)), dtype=torch.float32)
    scale_view = wav_rfft.view(1, 1, len(SCALES), -1)
    for start in range(0, len(windows), chunk_size):
        end = min(start + chunk_size, len(windows))
        wt = torch.from_numpy(np.ascontiguousarray(windows[start:end], dtype=np.float32))
        x_fft = torch.fft.rfft(wt, n=nfft, dim=-1)
        conv = torch.fft.irfft(x_fft.unsqueeze(2) * scale_view, n=nfft, dim=-1)
        for si, (s, conv_len, sl_start, sl_end) in enumerate(meta):
            coef = -math.sqrt(s) * torch.diff(conv[:, :, si, :conv_len], dim=-1)
            coef = coef[:, :, sl_start:sl_end]
            feats[start:end, :, si] = (coef * coef).mean(dim=-1)
    return feats.numpy()


def extract_patient_features(
    patient_dir: Path,
    patient: str,
    non_seizure_ratio: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    summary_path = patient_dir / f"{patient}-summary.txt"
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    intervals_map = parse_summary(summary_path)

    seizure_windows: list[np.ndarray] = []
    seizure_meta: list[dict] = []
    non_seizure_index: list[tuple[Path, int, float, float]] = []

    edf_files = sorted(patient_dir.glob("*.edf"))
    if not edf_files:
        raise FileNotFoundError(f"No .edf files found in {patient_dir}")

    for edf_path in edf_files:
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
        try:
            sfreq = float(raw.info["sfreq"])
            if not np.isclose(sfreq, SAMPLING_RATE):
                raise ValueError(f"{edf_path} sampling rate {sfreq} != {SAMPLING_RATE}")
            picks = resolve_canonical_picks(raw.ch_names)
            n_times = raw.n_times
            starts = np.arange(0, n_times - WINDOW_SIZE + 1, STRIDE)
            ivs = intervals_map.get(edf_path.stem, [])

            seiz_indices: list[int] = []
            for win_idx, start in enumerate(starts):
                s_sec = float(start / SAMPLING_RATE)
                e_sec = float((start + WINDOW_SIZE) / SAMPLING_RATE)
                is_seiz = any(s_sec < iv_e and e_sec > iv_s for iv_s, iv_e in ivs)
                if is_seiz:
                    seiz_indices.append(win_idx)
                else:
                    non_seizure_index.append((edf_path, win_idx, s_sec, e_sec))

            if seiz_indices:
                data = raw.get_data(picks=picks).astype(np.float32)
                for win_idx in seiz_indices:
                    st = int(starts[win_idx])
                    seizure_windows.append(data[:, st : st + WINDOW_SIZE])
                    seizure_meta.append({
                        "patient": patient,
                        "edf_file": edf_path.name,
                        "window_index": int(win_idx),
                        "label": 1,
                    })
        finally:
            raw.close()

    n_seiz = len(seizure_windows)
    n_neg_target = min(int(np.ceil(n_seiz * non_seizure_ratio)), len(non_seizure_index))
    chosen_idx = rng.choice(len(non_seizure_index), size=n_neg_target, replace=False)

    # Group sampled non-seizure indices by EDF file to read each selected EDF once.
    by_file: dict[Path, list[int]] = {}
    for ci in chosen_idx:
        edf_p, w_idx, _, _ = non_seizure_index[int(ci)]
        by_file.setdefault(edf_p, []).append(w_idx)

    neg_windows: list[np.ndarray] = []
    neg_meta: list[dict] = []
    for edf_p, win_list in sorted(by_file.items()):
        raw = mne.io.read_raw_edf(edf_p, preload=False, verbose=False)
        try:
            picks = resolve_canonical_picks(raw.ch_names)
            data = raw.get_data(picks=picks).astype(np.float32)
            for w_idx in sorted(win_list):
                st = w_idx * STRIDE
                neg_windows.append(data[:, st : st + WINDOW_SIZE])
                neg_meta.append({
                    "patient": patient,
                    "edf_file": edf_p.name,
                    "window_index": int(w_idx),
                    "label": 0,
                })
        finally:
            raw.close()

    all_win = np.stack(seizure_windows + neg_windows, axis=0).astype(np.float32)
    all_lbl = np.array([1] * n_seiz + [0] * len(neg_windows), dtype=np.float32)
    all_meta = seizure_meta + neg_meta

    feats = scalogram_batch(all_win)
    print(
        f"  {patient}: {len(edf_files):2d} EDFs | seizure={n_seiz:4d} | "
        f"non-seizure={len(neg_windows):4d} (from {len(non_seizure_index):,} total)",
        flush=True,
    )
    return feats, all_lbl, all_meta


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    xs, ys, metas = [], [], []
    for patient in sorted(args.patients):
        x_p, y_p, m_p = extract_patient_features(
            args.data_root / patient, patient, args.non_seizure_ratio, rng
        )
        xs.append(x_p)
        ys.append(y_p)
        metas.extend(m_p)

    x_all = np.concatenate(xs, axis=0).astype(np.float32)
    y_all = np.concatenate(ys, axis=0).astype(np.float32)
    meta_df = pd.DataFrame(metas)

    # Deterministic shuffle while keeping X, y, metadata aligned
    perm = rng.permutation(len(y_all))
    x_all = x_all[perm]
    y_all = y_all[perm]
    meta_df = meta_df.iloc[perm].reset_index(drop=True)

    np.save(args.output_dir / "balanced_train_X.npy", x_all, allow_pickle=False)
    np.save(args.output_dir / "balanced_train_y.npy", y_all, allow_pickle=False)
    meta_df.to_csv(args.output_dir / "balanced_train_metadata.csv", index=False)

    summary = {
        "patients": sorted(args.patients),
        "total_windows": int(len(y_all)),
        "seizure_windows": int((y_all == 1).sum()),
        "non_seizure_windows": int((y_all == 0).sum()),
        "feature_shape": list(x_all.shape),
        "per_patient_counts": meta_df.groupby(["patient", "label"]).size().unstack(fill_value=0).to_dict(),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {x_all.shape} to {args.output_dir.resolve()} (seizure={summary['seizure_windows']}, non_seizure={summary['non_seizure_windows']})")


if __name__ == "__main__":
    main()
