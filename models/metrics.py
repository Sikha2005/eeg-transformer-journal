"""Calibration and decision-threshold helpers for binary EEG classifiers."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def select_best_f1_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    tie_target: float = 0.5,
) -> tuple[float, float]:
    """Select the F1-maximizing threshold using midpoints between unique scores.

    Unlike scanning raw unique probability values (which picks the *lowest*
    positive edge when F1 saturates at 1.0, e.g., 0.971 or 0.998), midpoint
    candidates sit inside the separating margin and ties are broken by choosing
    the candidate closest to `tie_target` (default 0.5).
    """
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if labels.size == 0:
        return float(tie_target), 0.0

    uniq = np.unique(probs)
    if uniq.size == 1:
        score = float(f1_score(labels, probs >= uniq[0], zero_division=0))
        return float(tie_target), score

    # Every distinct binary partition falls between consecutive unique scores.
    candidates = 0.5 * (uniq[:-1] + uniq[1:])
    scores = np.array(
        [f1_score(labels, probs >= thr, zero_division=0) for thr in candidates],
        dtype=np.float64,
    )
    best_f1 = float(scores.max())
    tied = candidates[np.isclose(scores, best_f1, atol=1e-12)]
    best_thr = float(tied[np.argmin(np.abs(tied - tie_target))])
    return best_thr, best_f1
