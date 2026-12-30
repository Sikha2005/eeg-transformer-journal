#!/usr/bin/env python3
"""Step 2: Generate 4-second windows (50% overlap, canonical 23 channels) and seizure labels."""
from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from modified_transformer import CANONICAL_CHANNELS  # noqa: E402

warnings.filterwarnings(
    "ignore", message="Channel names are not unique", category=RuntimeWarning
)

SAMPLING_RATE = 256
WINDOW_SECONDS = 4.0
OVERLAP = 0.50
WINDOW_SIZE = int(SAMPLING_RATE * WINDOW_SECONDS)
STRIDE = int(WINDOW_SIZE * (1.0 - OVERLAP))
CHANNELS = len(CANONICAL_CHANNELS)


def parse_summary(summary_path: Path) -> dict[str, list[tuple[float, float]]]:
    """Parse both unnumbered ('Seizure Start Time:') and numbered ('Seizure N Start Time:') headers."""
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
            m_start = re.match(
                r"^Seizure(?:\s+\d+)?\s+Start Time:\s*([0-9]+(?:\.[0-9]+)?)", line
            )
            if m_start:
                pending_start = float(m_start.group(1))
                continue
            m_end = re.match(
                r"^Seizure(?:\s+\d+)?\s+End Time:\s*([0-9]+(?:\.[0-9]+)?)", line
            )
            if m_end and pending_start is not None:
                intervals[current_file].append((pending_start, float(m_end.group(1))))
                pending_start = None
    return intervals


def resolve_canonical_picks(ch_names: list[str]) -> list[int]:
    """Pick the 23 canonical 10-20 bipolar channels, avoiding '-' and 'VNS' channels."""
    name_to_idx = {name: idx for idx, name in enumerate(ch_names)}
    if all(ch in name_to_idx for ch in CANONICAL_CHANNELS):
        return [name_to_idx[ch] for ch in CANONICAL_CHANNELS]
    bipolar = [
        idx
        for idx, name in enumerate(ch_names)
        if name != "-" and not name.startswith("-") and "-" in name
    ]
    if len(bipolar) < CHANNELS:
        raise ValueError(
            f"Expected >= {CHANNELS} bipolar EEG channels, found {len(bipolar)} in {ch_names}"
        )
    return bipolar[:CHANNELS]


def is_seizure_window(
    start: float, end: float, intervals: list[tuple[float, float]]
) -> int:
    return int(
        any(
            start < interval_end and end > interval_start
            for interval_start, interval_end in intervals
        )
    )


def main() -> None:
    pipeline_root = THIS_DIR / "chbmit_scalogram"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-root", type=Path, default=pipeline_root / "edf_splits"
    )
    parser.add_argument("--output-root", type=Path, default=pipeline_root / "windows")
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(args.split_root / "edf_manifest.csv")
    records: list[dict] = []
    for _, row in manifest.iterrows():
        patient = str(row.patient)
        edf_path = Path(row.edf_path)
        if not edf_path.exists():
            raise FileNotFoundError(edf_path)
        summary_path = edf_path.parent / f"{patient}-summary.txt"
        if not summary_path.exists():
            raise FileNotFoundError(summary_path)

        intervals = parse_summary(summary_path)
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
        try:
            sfreq = float(raw.info["sfreq"])
            if not np.isclose(sfreq, SAMPLING_RATE):
                raise ValueError(
                    f"Expected sampling rate {SAMPLING_RATE} Hz in {edf_path}, got {sfreq}"
                )
            picks = resolve_canonical_picks(raw.ch_names)
            data = raw.get_data(picks=picks).astype(np.float32)
            if data.shape[0] != CHANNELS:
                raise ValueError(
                    f"Expected {CHANNELS} channels in {edf_path}, got {data.shape[0]}"
                )
            starts = np.arange(0, data.shape[1] - WINDOW_SIZE + 1, STRIDE)
            file_id = edf_path.stem
            split_name = str(row.split)
            out_dir = args.output_root / split_name / patient
            out_dir.mkdir(parents=True, exist_ok=True)

            for sample_index, start in enumerate(starts):
                start_sec = float(start / SAMPLING_RATE)
                end_sec = float((start + WINDOW_SIZE) / SAMPLING_RATE)
                label = is_seizure_window(
                    start_sec, end_sec, intervals.get(file_id, [])
                )
                window = data[:, start : start + WINDOW_SIZE]
                output_path = out_dir / f"{file_id}_{sample_index:06d}.npy"
                np.save(output_path, window, allow_pickle=False)
                records.append(
                    {
                        "split": split_name,
                        "patient": patient,
                        "edf_file": edf_path.name,
                        "window_index": int(sample_index),
                        "window_path": str(output_path),
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        "sampling_rate": SAMPLING_RATE,
                        "label": label,
                    }
                )
        finally:
            raw.close()

    manifest_df = pd.DataFrame(records)
    manifest_df.to_csv(args.output_root / "windows_manifest.csv", index=False)

    split_windows_dir = args.output_root.parent / "split_dataset" / "windows"
    split_windows_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "validation", "test"):
        split_df = manifest_df[manifest_df["split"] == split_name]
        split_df.to_csv(split_windows_dir / f"{split_name}_windows.csv", index=False)

    seizure_windows = (
        int((manifest_df["label"] == 1).sum()) if not manifest_df.empty else 0
    )
    print(
        f"Generated {len(records)} windows ({seizure_windows} seizure) from {len(manifest)} EDF files"
    )


if __name__ == "__main__":
    main()
