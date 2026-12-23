"""University of Bonn EEG dataset: loading, labelling, splitting, segmenting, normalising.

Bonn layout: 5 sets x 100 single-channel recordings, 4097 samples @ 173.61 Hz (23.6 s).
    Set A = Z  (healthy, eyes open)        Set B = O  (healthy, eyes closed)
    Set C = N  (interictal, opposite zone) Set D = F  (interictal, epileptogenic zone)
    Set E = S  (ictal / seizure)
Files are named e.g. Z001.txt, O042.txt, N100.TXT, F007.txt, S055.txt. The set is
taken from the filename prefix; if that fails, from a parent folder named
Z/O/N/F/S or A/B/C/D/E (e.g. "setE", "E", "S").
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

SAMPLING_RATE = 173.61
LETTER_TO_SET = {"Z": "A", "O": "B", "N": "C", "F": "D", "S": "E"}
VALID_SETS = set("ABCDE")

# Task name -> {Bonn set: binary label}; 1 = seizure.
TASKS: dict[str, dict[str, int]] = {
    "abcd_vs_e": {"A": 0, "B": 0, "C": 0, "D": 0, "E": 1},
    "a_vs_e": {"A": 0, "E": 1},
    "cd_vs_e": {"C": 0, "D": 0, "E": 1},
}


@dataclass
class Recording:
    path: Path
    bonn_set: str
    label: int
    signal: np.ndarray


def infer_bonn_set(path: Path) -> str | None:
    match = re.fullmatch(r"([ZONFS])\d+", path.stem, flags=re.IGNORECASE)
    if match:
        return LETTER_TO_SET[match.group(1).upper()]
    for folder in reversed(path.parent.parts):
        token = re.sub(r"^(set|bonn)[_\- ]*", "", folder.strip(), flags=re.IGNORECASE).upper()
        if token in LETTER_TO_SET:
            return LETTER_TO_SET[token]
        if token in VALID_SETS:
            return token
    return None


def load_recordings(data_dir: Path, task: str = "abcd_vs_e") -> list[Recording]:
    """Recursively load every .txt file under data_dir and label it automatically."""
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; choose from {sorted(TASKS)}.")
    label_map = TASKS[task]
    files = sorted(p for p in Path(data_dir).rglob("*") if p.is_file() and p.suffix.lower() == ".txt")
    if not files:
        raise FileNotFoundError(f"No .txt files found under {data_dir}.")

    recordings: list[Recording] = []
    skipped: list[Path] = []
    for path in files:
        bonn_set = infer_bonn_set(path)
        if bonn_set is None:
            skipped.append(path)
            continue
        if bonn_set not in label_map:
            continue  # set not used by this task (e.g. B/C/D for a_vs_e)
        signal = np.loadtxt(path, dtype=np.float32).reshape(-1)
        recordings.append(Recording(path, bonn_set, label_map[bonn_set], signal))

    if skipped:
        print(f"[dataset] Skipped {len(skipped)} .txt file(s) with no recognisable set, "
              f"e.g. {skipped[0]}")
    if not recordings:
        raise RuntimeError(f"No Bonn recordings matched task {task!r} under {data_dir}.")
    counts = {s: sum(r.bonn_set == s for r in recordings) for s in sorted(label_map)}
    print(f"[dataset] Loaded {len(recordings)} recordings per set: {counts}")
    return recordings


def split_recordings(
    recordings: list[Recording], seed: int = 42, val_size: float = 0.15, test_size: float = 0.15
) -> dict[str, list[Recording]]:
    """70/15/15 split at RECORDING level, stratified by Bonn set (hence also by label).

    Splitting before segmentation guarantees no window of a test recording is seen
    in training. Uses the same two-step train_test_split as the CHB-MIT pipeline.
    """
    indices = np.arange(len(recordings))
    strata = np.array([r.bonn_set for r in recordings])
    train_idx, temp_idx = train_test_split(
        indices, test_size=val_size + test_size, random_state=seed, stratify=strata
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=test_size / (val_size + test_size), random_state=seed,
        stratify=strata[temp_idx],
    )
    return {name: [recordings[i] for i in idx]
            for name, idx in (("train", train_idx), ("validation", val_idx), ("test", test_idx))}


def segment_signal(signal: np.ndarray, segment_length: int, stride: int) -> np.ndarray:
    if len(signal) < segment_length:
        raise ValueError(f"Signal of length {len(signal)} shorter than segment {segment_length}.")
    starts = range(0, len(signal) - segment_length + 1, stride)
    return np.stack([signal[s:s + segment_length] for s in starts])


class ZScoreNormalizer:
    """Z-score normalisation.

    mode="global":      (x - mean_train) / std_train, statistics fitted on the training
                        split only (mirrors the CHB-MIT pipeline; keeps amplitude info).
    mode="per_segment": each segment standardised by its own mean/std.
    """

    def __init__(self, mode: str = "global", mean: float = 0.0, std: float = 1.0):
        if mode not in ("global", "per_segment"):
            raise ValueError("normalization mode must be 'global' or 'per_segment'.")
        self.mode, self.mean, self.std = mode, float(mean), float(std)

    def fit(self, segments: np.ndarray) -> "ZScoreNormalizer":
        if self.mode == "global":
            self.mean = float(segments.mean())
            self.std = float(segments.std()) or 1.0
        return self

    def transform(self, segments: np.ndarray) -> np.ndarray:
        if self.mode == "global":
            return ((segments - self.mean) / self.std).astype(np.float32)
        mean = segments.mean(axis=1, keepdims=True)
        std = segments.std(axis=1, keepdims=True)
        std[std < 1e-6] = 1.0
        return ((segments - mean) / std).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mode": self.mode, "mean": self.mean, "std": self.std}


class BonnSegmentDataset(Dataset):
    """Windows cut from a list of recordings. Each item: (signal[segment_length], label)."""

    def __init__(self, recordings: list[Recording], segment_length: int, stride: int):
        segments, labels, record_ids, positions = [], [], [], []
        for record_id, recording in enumerate(recordings):
            windows = segment_signal(recording.signal, segment_length, stride)
            segments.append(windows)
            labels.extend([recording.label] * len(windows))
            record_ids.extend([record_id] * len(windows))
            positions.extend(range(len(windows)))
        self.recordings = recordings
        self.segments = np.concatenate(segments).astype(np.float32)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.record_ids = np.asarray(record_ids, dtype=np.int64)
        self.positions = np.asarray(positions, dtype=np.int64)

    def apply_normalizer(self, normalizer: ZScoreNormalizer) -> None:
        self.segments = normalizer.transform(self.segments)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.segments[index]), torch.tensor(self.labels[index])
