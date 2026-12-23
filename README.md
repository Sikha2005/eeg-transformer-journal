# EEG Conformer-Transformer (Journal Work)

Private research repository consolidating the previous **CHB-MIT** and **University of Bonn** EEG Transformer pipelines and introducing a unified **Conformer-style Transformer with Attention/CLS Pooling and Explainable AI (XAI)** attention maps.

## Repository Structure

```text
eeg-transformer-journal/
├── models/
│   ├── conformer_transformer.py   # Unified EEGJournalTransformer (signal_1d + tokens_2d)
│   ├── xai.py                     # Attention rollout, importance extraction, plotting
│   └── __init__.py
├── bonn/
│   ├── original/                  # Previous bonn_transformer Python files (baseline)
│   ├── results/                   # Baseline Bonn test metrics & run summary JSONs
│   └── train_conformer.py         # New Conformer + XAI training/ablation script
├── chbmit/
│   ├── original/                  # Previous CHB-MIT step01–step06 Python scripts
│   ├── results/                   # Baseline Optuna & Stage-2 SNN metrics JSONs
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
| Bonn (`abcd_vs_e`) | 1D Patch Transformer (segment-level, thr=0.9981) | 0.9733 | 0.9286 | 0.9831 | 0.9123 | `bonn/results/run_summary.json` |

> **Journal-reviewer notes from inspecting the original scripts:**
> 1. **CHB-MIT splitting:** `step01_split_chbmit_patients.py` splits EDFs *within* patients, and `step05_optuna_transformer.py` splits `balanced_train_X.npy` randomly by window (184 test windows). For journal publication, add strictly **patient-disjoint / Leave-One-Patient-Out (LOPO)** evaluation on the full imbalanced test set.
> 2. **Calibration:** Both baselines hit very high decision thresholds (`0.963` CHB-MIT, `0.998` Bonn). The new training scripts add label smoothing, higher weight decay (`1e-2`), cosine LR with warmup, and optional mild EEG augmentation.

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

# CHB-MIT (Conformer + CLS Pooling + XAI)
python chbmit/train_conformer.py --feature-dir "C:/path/to/scalogram_features" --pooling cls
```

## Ablation Roadmap

- [ ] Run baseline vs. `+Conv stem` vs. `+Conformer Conv module` vs. `+Attention / CLS pooling` on Bonn & CHB-MIT
- [ ] Add patient-disjoint LOPO cross-validation for CHB-MIT and report FPR/hour
- [ ] Add temperature scaling / Expected Calibration Error (ECE)
- [ ] Export journal attention heatmaps & clinical channel-importance figures
- [ ] Optional: RMSNorm + INT8 QAT branch for PYNQ-Z2 FPGA comparison
