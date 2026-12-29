"""Evaluate trained LOPO models on continuous unbalanced held-out patient EDFs.

Computes true clinical Sensitivity, Specificity, and False Positives per Hour
(raw window-level and k-of-m event-smoothed) across continuous recordings of each
unseen test patient, without downsampling non-seizure hours.

Example:
    python chbmit/eval_continuous_lopo.py ^
        --data-root D:\\chbmit_dataset ^
        --lopo-dir D:\\chbmit_lopo_folds ^
        --run-dir outputs\\chbmit_lopo_compact
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import mne
import numpy as np
import torch

warnings.filterwarnings("ignore", message="Channel names are not unique", category=RuntimeWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import (
    EEGJournalTransformer,
    JournalTransformerConfig,
    compute_fp_per_hour,
    compute_specificity,
)
from prepare_features import (
    SAMPLING_RATE,
    STRIDE,
    WINDOW_SIZE,
    parse_summary,
    resolve_canonical_picks,
    scalogram_batch,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, required=True, help="Root folder containing chb01..chb11 EDFs.")
    p.add_argument("--lopo-dir", type=Path, required=True, help="Folder containing fold_chbXX/normalization.npz.")
    p.add_argument("--run-dir", type=Path, required=True, help="Folder containing fold_chbXX/best_model.pt.")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Decision threshold for continuous evaluation (default 0.5; use -1 for checkpoint val threshold).")
    p.add_argument("--patients", nargs="*", default=None, help="Optional subset of patients (e.g., chb01 chb02).")
    p.add_argument("--smooth-k", type=int, default=3)
    p.add_argument("--smooth-m", type=int, default=5)
    p.add_argument("--refractory-windows", type=int, default=15)
    p.add_argument("--max-edfs-per-patient", type=int, default=0,
                   help="Optional cap per patient for quick tests (0 = all EDFs).")
    return p.parse_args()


def load_fold_model(ckpt_path: Path, device: torch.device) -> tuple[EEGJournalTransformer, float, str]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = dict(ckpt["config"])
    cfg_dict["stem_kernels"] = tuple(cfg_dict["stem_kernels"])
    model = EEGJournalTransformer(JournalTransformerConfig(**cfg_dict)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, float(ckpt["validation_threshold"]), str(ckpt.get("norm_mode", "global"))


@torch.inference_mode()
def score_edf(
    edf_path: Path,
    intervals: list[tuple[float, float]],
    model: EEGJournalTransformer,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    batch_size: int,
    norm_mode: str = "global",
) -> tuple[np.ndarray, np.ndarray]:
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
    try:
        picks = resolve_canonical_picks(raw.ch_names)
        data = raw.get_data(picks=picks).astype(np.float32)
    finally:
        raw.close()

    starts = np.arange(0, data.shape[1] - WINDOW_SIZE + 1, STRIDE)
    if len(starts) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    labels = np.empty(len(starts), dtype=np.int64)
    probs = np.empty(len(starts), dtype=np.float32)

    for b_start in range(0, len(starts), batch_size):
        b_ends = min(b_start + batch_size, len(starts))
        batch_wins = np.stack([data[:, int(s) : int(s) + WINDOW_SIZE] for s in starts[b_start:b_ends]])
        for idx, s in enumerate(starts[b_start:b_ends]):
            s_sec = float(s / SAMPLING_RATE)
            e_sec = float((s + WINDOW_SIZE) / SAMPLING_RATE)
            labels[b_start + idx] = int(any(s_sec < iv_e and e_sec > iv_s for iv_s, iv_e in intervals))

        feats = scalogram_batch(batch_wins)
        feats = (np.log10(np.maximum(feats, 1e-20)) - mean) / std
        if norm_mode == "window":
            f_mean = feats.mean(axis=(1, 2), keepdims=True)
            f_std = feats.std(axis=(1, 2), keepdims=True)
            f_std[f_std < 1e-6] = 1.0
            feats = (feats - f_mean) / f_std
        logits, _ = model(torch.from_numpy(feats.astype(np.float32)).to(device))
        probs[b_start:b_ends] = torch.sigmoid(logits).cpu().numpy()

    return labels, probs


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_dirs = sorted(p for p in args.run_dir.glob("fold_*") if p.is_dir())
    if not fold_dirs:
        raise FileNotFoundError(f"No fold_* folders found in {args.run_dir}")

    fold_metrics: list[dict] = []
    stride_sec = float(STRIDE / SAMPLING_RATE)

    for fold_run_dir in fold_dirs:
        fold_name = fold_run_dir.name
        patient = fold_name.removeprefix("fold_")
        if args.patients and patient not in args.patients:
            continue
        ckpt_path = fold_run_dir / "best_model.pt"
        norm_path = args.lopo_dir / fold_name / "normalization.npz"
        if not ckpt_path.exists() or not norm_path.exists():
            print(f"[skip] {fold_name}: missing checkpoint or normalization.npz")
            continue

        norm = np.load(norm_path)
        mean = norm["mean"][0] if norm["mean"].ndim == 3 else norm["mean"]
        std = norm["std"][0] if norm["std"].ndim == 3 else norm["std"]
        model, val_thr, norm_mode = load_fold_model(ckpt_path, device)
        thr = val_thr if args.threshold < 0 else float(args.threshold)

        patient_dir = args.data_root / patient
        intervals_map = parse_summary(patient_dir / f"{patient}-summary.txt")
        edfs = sorted(patient_dir.glob("*.edf"))
        if args.max_edfs_per_patient > 0:
            # Ensure seizure EDFs are always included first when capping EDF count for quick checks.
            seiz_edfs = [e for e in edfs if intervals_map.get(e.stem)]
            non_edfs = [e for e in edfs if not intervals_map.get(e.stem)]
            edfs = (seiz_edfs + non_edfs)[: args.max_edfs_per_patient]

        all_y, all_p = [], []
        smoothed_alarms_total = 0
        non_seiz_hours_total = 0.0

        for edf_path in edfs:
            y_edf, p_edf = score_edf(
                edf_path,
                intervals_map.get(edf_path.stem, []),
                model,
                mean,
                std,
                device,
                args.batch_size,
                norm_mode=norm_mode,
            )
            if y_edf.size == 0:
                continue
            pred_edf = (p_edf >= thr).astype(np.int64)
            fp_edf = compute_fp_per_hour(
                y_edf,
                pred_edf,
                stride_seconds=stride_sec,
                smooth_k=args.smooth_k,
                smooth_m=args.smooth_m,
                refractory_windows=args.refractory_windows,
            )
            smoothed_alarms_total += int(fp_edf["smoothed_false_alarms"])
            non_seiz_hours_total += float(fp_edf["non_seizure_hours"])
            all_y.append(y_edf)
            all_p.append(p_edf)

        y_cat = np.concatenate(all_y)
        p_cat = np.concatenate(all_p)
        pred_cat = (p_cat >= thr).astype(np.int64)
        raw_fp = int(np.sum((y_cat == 0) & (pred_cat == 1)))

        res = {
            "fold": fold_name,
            "patient": patient,
            "edfs_evaluated": len(edfs),
            "total_windows": int(len(y_cat)),
            "seizure_windows": int((y_cat == 1).sum()),
            "non_seizure_hours": float(non_seiz_hours_total),
            "threshold": thr,
            "accuracy": float(accuracy_score(y_cat, pred_cat)),
            "precision": float(precision_score(y_cat, pred_cat, zero_division=0)),
            "recall": float(recall_score(y_cat, pred_cat, zero_division=0)),
            "specificity": compute_specificity(y_cat, pred_cat),
            "f1": float(f1_score(y_cat, pred_cat, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_cat, p_cat)) if len(np.unique(y_cat)) == 2 else None,
            "raw_false_positives": raw_fp,
            "fp_per_hour": float(raw_fp / non_seiz_hours_total) if non_seiz_hours_total > 0 else None,
            "smoothed_false_alarms": smoothed_alarms_total,
            "fp_per_hour_smoothed": float(smoothed_alarms_total / non_seiz_hours_total) if non_seiz_hours_total > 0 else None,
        }
        (fold_run_dir / "continuous_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        fold_metrics.append(res)
        print(
            f"{patient}: hrs={non_seiz_hours_total:5.1f}h | Acc={res['accuracy']:.4f} "
            f"Sens={res['recall']:.4f} Spec={res['specificity']:.4f} "
            f"FP/h(raw)={res['fp_per_hour']:.2f} FP/h(smooth)={res['fp_per_hour_smoothed']:.2f}"
        )

    agg = {}
    for key in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "fp_per_hour", "fp_per_hour_smoothed"):
        vals = [m[key] for m in fold_metrics if m.get(key) is not None]
        agg[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)} if vals else None

    out = {"n_folds": len(fold_metrics), "aggregate": agg, "folds": fold_metrics}
    out_path = args.run_dir / "continuous_lopo_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved continuous LOPO summary to {out_path.resolve()}")


if __name__ == "__main__":
    main()
