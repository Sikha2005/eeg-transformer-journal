#!/usr/bin/env python3
"""Step 1: Create deterministic EDF splits for the selected CHB-MIT patients."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PATIENTS = [f"chb{i:02d}" for i in range(1, 12)]
EXCLUDED = {"chb04", "chb06"}
PATIENTS = [patient for patient in PATIENTS if patient not in EXCLUDED]
SEED = 42


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    default_data = Path("D:/chbmit_dataset")
    if not default_data.exists():
        default_data = root / "dataset"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=default_data)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=root / "chbmit_scalogram" / "edf_splits",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    return parser.parse_args()


def discover_edfs(data_root: Path) -> list[tuple[str, Path]]:
    records: list[tuple[str, Path]] = []
    for patient in PATIENTS:
        patient_root = data_root / patient
        if not patient_root.exists():
            continue
        for edf_path in sorted(patient_root.glob("*.edf")):
            records.append((patient, edf_path))
    if not records:
        raise FileNotFoundError(f"No EDF files found under {data_root}")
    return records


def main() -> None:
    args = parse_args()
    if not np.isclose(args.train_ratio + args.validation_ratio + args.test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")

    records = discover_edfs(args.data_root)
    patients = {patient for patient, _ in records}
    missing = set(PATIENTS) - patients
    if missing:
        raise FileNotFoundError(f"Missing patient directories: {sorted(missing)}")

    split_by_patient: dict[str, list[Path]] = {"train": [], "validation": [], "test": []}
    rng = np.random.default_rng(SEED)
    for patient in PATIENTS:
        patient_edfs = [path for current_patient, path in records if current_patient == patient]
        patient_edfs = rng.permutation(np.asarray(patient_edfs, dtype=object))
        if len(patient_edfs) < 3:
            raise ValueError(f"Patient {patient} has fewer than three EDF files")
        train_count = max(1, int(round(len(patient_edfs) * args.train_ratio)))
        validation_count = max(1, int(round(len(patient_edfs) * args.validation_ratio)))
        if train_count + validation_count >= len(patient_edfs):
            validation_count = 1
            train_count = max(1, len(patient_edfs) - 2)
        split_by_patient["train"].extend(patient_edfs[:train_count])
        split_by_patient["validation"].extend(
            patient_edfs[train_count : train_count + validation_count]
        )
        split_by_patient["test"].extend(patient_edfs[train_count + validation_count :])

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for split_name, paths in split_by_patient.items():
        for path in paths:
            patient = path.parent.name
            rows.append(
                {
                    "split": split_name,
                    "patient": patient,
                    "edf_file": path.name,
                    "edf_path": str(path),
                }
            )
    pd.DataFrame(rows).to_csv(output_root / "edf_manifest.csv", index=False)
    summary = {
        "patients": PATIENTS,
        "excluded_patients": sorted(EXCLUDED),
        "edf_files": len(records),
        "splits": {name: len(paths) for name, paths in split_by_patient.items()},
        "seed": SEED,
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
