# EEG Conformer-Transformer (Journal Work)

Private research repository consolidating the previous **CHB-MIT** and **University of Bonn** EEG Transformer pipelines and introducing a unified **Conformer-style Transformer with Attention/CLS Pooling and Explainable AI (XAI)** attention maps.

## Repository Structure

```text
eeg-transformer-journal/
├── models/
│   ├── conformer_transformer.py   # Unified EEGJournalTransformer (signal_1d + tokens_2d)
│   ├── metrics.py                 # Margin-midpoint F1 threshold selector
│   ├── xai.py                     # Attention rollout, importance extraction, plotting
│   └── __init__.py
├── bonn/
│   ├── original/                  # Previous bonn_transformer Python files (baseline)
│   ├── results/                   # Baseline Bonn test metrics & run summary JSONs
│   └── train_conformer.py         # New Conformer + XAI training/ablation script
├── chbmit/
│   ├── original/                  # Previous CHB-MIT step01–step06 Python scripts
│   ├── results/                   # Baseline Optuna & Stage-2 SNN metrics JSONs
│   ├── split_lopo.py              # Patient-disjoint LOPO fold builder (excl. chb04, chb06)
│   ├── run_lopo.py                # Runs train_conformer.py across LOPO folds + mean±std
│   └── train_conformer.py         # New Conformer + XAI training/ablation script
├── scripts/
│   └── verify_models.py           # Forward/backward, attention, XAI & param-count checks
├── requirements.txt
└── .gitignore
```

## Baseline Results (Previous Work)

| Dataset | Model | Accuracy | F1 | ROC-AUC | Cohen's κ | Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| CHB-MIT | Optuna Transformer (`d=128, H=2, L=3, FF=512`) | 0.9946 | 0.9933 | 0.9979 | 0.9887 | `chbmit/results/optuna_test_metrics.json` |
| CHB-MIT | Stage-2 SNN on Transformer embeddings | 0.9783 | 0.9730 | 0.9982 | 0.9548 | `chbmit/results/stage2_snn_metrics.json` |
| Bonn (`abcd_vs_e`) | 1D Patch Transformer (segment-level, thr=0.5) | 0.9733 | 0.9298 | 0.9831 | 0.9134 | `bonn/results/run_summary.json` |

## New Conformer Results (Bonn `abcd_vs_e`, 300 Held-Out Segments)

Trained on `D:\downloads\bonn_eeg` (500 recordings, 70/15/15 recording-level split, seed `42`, label smoothing `0.05`, weight decay `1e-2`, cosine LR + warmup, mild EEG augmentation):

| Model | Params | Best Ep | Acc (`0.5`) | Recall (`0.5`) | F1 (`0.5`) | ROC-AUC | κ (`0.5`) | Test BCE Loss | Edge Thr → F1 | Midpoint Thr → F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Original Baseline | 603,521 | 60 | 0.9733 | 0.8833 | 0.9298 | 0.9831 | 0.9134 | 0.2484 | `0.9981` → 0.9286 | — |
| **Conformer + Attention** | 791,840 | 11 | **0.9800** | **0.9167** | **0.9483** | **0.9930** | **0.9359** | 0.0936 | `0.9712` → 0.8785 | `0.7150` → **0.9391** |
| **Conformer + `[CLS]`** | 775,519 | 12 | **0.9800** | **0.9167** | **0.9483** | 0.9551 | **0.9359** | **0.0913** | `0.8665` → 0.9391 | `0.4693` → **0.9483** |

> **Threshold-selection fix (`models/metrics.py`):**
> On saturated validation sets (`val_f1 = 1.0`), the legacy `f1_at_best_threshold` picked the lowest positive edge (`0.9712` / `0.9981`), hurting test recall. `select_best_f1_threshold` evaluates midpoints between consecutive unique scores and breaks ties closest to `0.5`, raising Bonn Conformer+Attention test F1 from `0.8785` to **`0.9391`** (and Conformer+`[CLS]` from `0.9391` to **`0.9483`**) with zero test-set tuning.

> **Journal-reviewer notes from inspecting the original scripts:**
> 1. **CHB-MIT splitting:** `step01_split_chbmit_patients.py` splits EDFs *within* patients (`chb01`–`chb11`, excluding `chb04` and `chb06`), and `step05_optuna_transformer.py` splits `balanced_train_X.npy` randomly by window (184 test windows). Use **`chbmit/split_lopo.py` + `chbmit/run_lopo.py`** below for strictly patient-disjoint Leave-One-Patient-Out (LOPO) evaluation.
> 2. **Calibration:** Both baselines hit very high decision thresholds (`0.963` CHB-MIT, `0.998` Bonn). The new training scripts add label smoothing, higher weight decay (`1e-2`), cosine LR with warmup, margin-midpoint threshold selection, and optional mild EEG augmentation.

## New Journal Architecture (`models/conformer_transformer.py`)

Upgrades over the original pre-LN `nn.TransformerEncoder` + mean pooling:

1. **Convolutional Stem (`--stem-type conv`)**
   - `signal_1d` (Bonn): overlapping multi-scale Conv1D branches (`kernels=(15, 31, 63)`) projected to tokens.
   - `tokens_2d` (CHB-MIT): local Conv1D residual feature mixing inside each channel token before linear projection.
2. **Conformer Encoder Block**
   - Optional Macaron half-step FFNs (`--no-macaron-ffn` to ablate).
   - Explicit Multi-Head Self-Attention returning post-softmax weights `(B, H, N, N)`.
   - Depthwise-separable Conv module (`--no-conv-module` to ablate); `[CLS]` token is excluded from the 1D convolution.
   - DropPath (stochastic depth) and optional `--norm-type rmsnorm` for FPGA ablation.
3. **Pooling & Classification (`--pooling attention|cls|mean_max|mean`)**
   - **Gated Attention Pooling** returns normalized token weights `(B, N)` for XAI.
   - **`[CLS]` token** uses final-layer `[CLS] → token` attention for XAI.
   - Multi-class support via `num_classes > 1`.
4. **Explainability (`models/xai.py`)**
   - Attention rollout (`attention_rollout`) + per-sample signal importance plots (Bonn) and channel importance bar charts (CHB-MIT).

## Quick Verification & Training

```bash
# Verify shapes, gradients, attention normalization, XAI plotting, and param counts
python scripts/verify_models.py

# Bonn (Conformer + Attention Pooling + XAI)
python bonn/train_conformer.py --data-dir "C:/path/to/bonn_eeg" --pooling attention --augment

# CHB-MIT single split (Conformer + CLS Pooling + XAI)
python chbmit/train_conformer.py --feature-dir "C:/path/to/scalogram_features" --pooling cls

# CHB-MIT strict patient-disjoint LOPO (run where balanced_train_X/y.npy & metadata CSV live)
python chbmit/split_lopo.py \
  --feature-dir /path/to/chbmit_scalogram/scalogram_features \
  --output-dir /path/to/chbmit_scalogram/lopo_folds
python chbmit/run_lopo.py \
  --lopo-dir /path/to/chbmit_scalogram/lopo_folds \
  --output-dir outputs/chbmit_lopo_attention \
  --pooling attention --stem-type conv
```

## Ablation Roadmap

- [x] Fix validation threshold selection (`models/metrics.py` margin-midpoint selector)
- [x] Add strict patient-disjoint CHB-MIT LOPO fold builder & multi-fold runner (`chbmit/split_lopo.py`, `chbmit/run_lopo.py`)
- [x] Run Bonn baseline vs. `Conformer + Attention` vs. `Conformer + [CLS]` + export XAI figures
- [ ] Run `chbmit/run_lopo.py` on the full `chb01`–`chb11` (excl. `chb04`, `chb06`) feature machine & report FPR/hour
- [ ] Add Bonn component ablations (`Patch+Mean`, `+Conv stem`, `+Conformer Conv`) and multi-seed mean±std
- [ ] Add temperature scaling / Expected Calibration Error (ECE)
- [ ] Optional: RMSNorm + INT8 QAT branch for PYNQ-Z2 FPGA comparison
