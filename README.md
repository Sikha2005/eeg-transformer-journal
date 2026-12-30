      # EEG Transformer — CHB-MIT Seizure Detection (Journal Work)

Private research repository focused on **patient-disjoint epileptic seizure detection on CHB-MIT (`chb01`–`chb11`, excluding `chb04` and `chb06`; 9 patients, 23 channels, 4 s windows @ 256 Hz)** using a **Conformer-style EEG Transformer (no Graph)** with Attention/`[CLS]` pooling, Explainable AI (XAI), clinical **FP/hour**, and compact edge/FPGA-ready sizing.

*(Legacy `bonn/` baseline & Conformer ablation files remain archived in `bonn/` for reference.)*

---

## Repository Structure

```text
eeg-transformer-journal/
├── models/
│   ├── conformer_transformer.py   # Unified EEGJournalTransformer (tokens_2d + signal_1d)
│   ├── metrics.py                 # Margin-midpoint F1 threshold selector
│   ├── xai.py                     # Attention rollout & channel/token importance plots
│   └── __init__.py
├── chbmit/
│   ├── original/                  # Original CHB-MIT step01–step06 scripts (baseline + Optuna + SNN)
│   ├── results/                   # Baseline Optuna & Stage-2 SNN test metrics JSONs
│   ├── download_chbmit.py         # Parallel resumable PhysioNet downloader (SHA256 verified)
│   ├── prepare_features.py        # Canonical 23-ch Morlet CWT extractor (fixes chb07-11 & chb11 bugs)
│   ├── split_lopo.py              # Strict 9-patient LOPO fold builder (excl. chb04, chb06)
│   ├── run_lopo.py                # Runs train_conformer.py across all LOPO folds + mean±std
│   ├── eval_continuous_lopo.py    # Streams full continuous EDFs for clinical FP/hour
│   ├── train_conformer.py         # Conformer/Transformer + Attention/CLS + XAI training script
│   └── DATASET_INFO.md            # PhysioNet cohort details, citations & preprocessing bug audit
├── bonn/                          # Archived Bonn dataset baseline & experiments
├── scripts/
│   └── verify_models.py           # Forward/backward, attention, XAI & param-count checks
├── requirements.txt
└── .gitignore
```

---

## Literature & Project Comparison Table (CHB-MIT Focus)

*Ready-to-paste benchmark table comparing recent EEG Transformer / Graph-Transformer literature against our existing baseline and compact journal targets. `Params`, `MACs`, and `Latency` for our models are measured directly on single-window `(1, 23, 32)` PyTorch CPU inference.*

| Paper / Model | Authors & Year | Task / Domain | Key Innovation / Mechanism | Dataset & Protocol | Acc (%) | Sens / Recall (%) | Spec (%) | False Positives / hr | Params | MACs (M) | Latency (ms) | Key Notes / Limitations |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **DBConformer** | Wu et al. (2025/2026, *IEEE JBHI*) | MI, Seizure, SSVEP | Parallel temporal & spatial Conformer branches + lightweight channel attention | 9 datasets (incl. CHSZ, NICU) | 77.67 | *NR* | *NR* | *NR* | 92,066 | — | 8.700 | Peaks at 2 layers & 2 heads; overfits past 4 layers |
| **EEG Conformer** | Song et al. (2022/2023, *IEEE TNSRE*) | MI & Emotion | Conv patch stem + Transformer + Class Activation Topography | BCI-IV-2a/2b, SEED (per-subject) | — | *NR* | *NR* | *NR* | 789,668 | — | 3.537 | Heavy FC head; per-subject training only |
| **FGPT** | Tan et al. (*N/A*) | Cognitive & MI | Sparse frequency-gated prompt tokens prepended & removed after attention | 4 EEG datasets (**LOSO**) | 83.73 | *NR* | *NR* | *NR* | — | — | — | +5.45% from prompt token under LOSO |
| **EMGT-Net** | Kumar et al. (2026, *INCECT*) | Seizure Detection | DWT + STFT + GNN electrode topology + Transformer + SHAP/XAI | CHB-MIT, Bonn, TUH | 98.14 | 98.36 | 97.95 | *NR* | — | — | 24.100 | Heavy preprocessing (ICA+DWT+STFT); no Params/FP-hr |
| **Dual-Stream Graph Transformer** | Malhotra et al. (2026, *IEEE TIM*) | 5-class Neuro Diagnosis | 14 fractal/spectral node features + Coherence/PLV + Spatial-Temporal GCN-Transformer | 6 cohorts (19 ch, 250 Hz) | 98.16 | *NR* | *NR* | *NR* | 1,250,000 | — | 0.348 | 1.25M params; not binary CHB-MIT seizure LOPO |
| **TGT** | Varkey et al. (*N/A*) | 4-class Seizure Prediction | WPD+EMD+ICA + Mixup + Graph Wavelet + GAT + Transformer | CHB-MIT (23 patients) | 96.20 | *NR* | *NR* | *NR* | — | — | — | Recall, Specificity, FP/hr, and Params not reported |
| **Ours — Original Baseline** *(step05)* | Existing Work (`d=64, H=4, L=2, FF=128`) | CHB-MIT Seizure | 23-ch Morlet CWT (log10+z) + Pre-LN Transformer + Mean Pool | `chb01`–`11` excl. `04,06` | — | — | — | *NR* | 70,721 | 1.690 | 0.637 | Baseline config (`step05_train_transformer_encoder.py`) |
| **Ours — Optuna Baseline** *(step05_optuna)* | Existing Work (`d=128, H=2, L=3, FF=512`) | CHB-MIT Seizure | Optuna-tuned Pre-LN Transformer (`best_trial=21`, thr `0.963`) | `chb01`–`11` excl. `04,06` *(random split, 184 test win)* | **99.46** | **100.00** | **99.09** | *NR* *(1/110 neg win)* | 602,369 | 14.067 | 1.207 | Random window split on balanced data; edge thr `0.963` |
| **Ours — Stage-2 SNN** *(step06)* | Existing Work (`64 -> 128 LIF, T=10`) | CHB-MIT Seizure | Frozen Transformer embeddings repeated `10×` into 2-layer LIF SNN | `chb01`–`11` excl. `04,06` *(184 test win)* | 97.83 | 97.30 | 98.18 | *NR* *(2/110 neg win)* | — | — | — | Static pooled vector repeated; no real temporal dynamics |
| **Ours — Full Conformer-Attn** *(LOPO balanced, thr `0.5`)* | New (`d=128, H=4, L=3, FF=256, k=5`) | CHB-MIT Seizure | 3-layer Macaron Conformer + Gated Attn Pool + XAI | **9-fold LOPO** (`1.5:1`, `5,598` win) | **87.02** *(AUC 94.98)* | **84.39** | **88.78** | — | 773,012 | 17.928 | 3.451 | `F1=0.8349`, `κ=0.7304`; 5.7× heavier than `--compact` |
| **Ours — Compact Conformer-Attn** *(LOPO `1.5:1`, thr `0.5`)* | New (`--compact`: `d=64, H=4, L=2, FF=128, k=5`) | CHB-MIT Seizure + Edge | Compact 2-layer Conformer + Gated Attn Pool + XAI | **9-fold LOPO** (`1.5:1`, `5,598` win) | 85.18 *(AUC **96.15**)* | **84.52** | 85.63 | — | **134,772** | **3.166** | **2.205** | Higher LOPO AUC & tighter std (`±3.9%`) at 5.7× fewer MACs |
| **Ours — Compact Conformer-Attn** *(Continuous 144.95 h, `1.5:1`)* | New (`--compact`, `1.5:1` prior) | CHB-MIT Seizure + Edge | Same 9 LOPO models streamed on continuous unbalanced EDFs | **9-fold LOPO** (`144.95 h`, `263,154` win, 44 seiz) | 86.92 *(AUC **96.26**)* | **84.52** | 87.09 | 20.48 *(3-of-5)* | **134,772** | **3.166** | **2.205** | `chb01/02/03/11` FP/hr = `0.61–5.54`; `chb09` shift pulls mean up |
| **Ours — Compact Conformer-Attn** *(Continuous 144.95 h, `5:1`)* | New (`--compact`, `5:1` prior) | CHB-MIT Seizure + Edge | Trained with `--non-seizure-ratio 5.0` (`13,428` win) | **9-fold LOPO** (`144.95 h`, `263,154` win, 44 seiz) | **91.99** *(AUC 93.64)* | 75.69 | **92.36** | **13.46** *(3-of-5)* | **134,772** | **3.166** | 3.948 | Cuts raw FP/hr by **40.8%** & smoothed FP/hr by **34.3%** |

> *`*NR*` = Not reported in paper. Existing baseline Sensitivity (`74/74 = 100.00%`) and Specificity (`109/110 = 99.09%`) come from `chbmit/results/optuna_test_metrics.json`; Stage-2 SNN Specificity (`108/110 = 98.18%`) is derived from `chbmit/results/stage2_snn_metrics.json` (`184` test windows: `74` pos, `110` neg). Neither reported continuous unbalanced **False Positives / hr**.*

---

## Measured 9-Fold LOPO & Continuous EDF Results (`Compact Conformer-Attn`, 134,772 Params)

Evaluated strictly patient-disjoint across all **9 patients** (`chb01`–`chb11`, excluding `chb04` & `chb06`; all **44 seizures** / `2,238` seizure windows) at fixed `threshold = 0.5` ([compact_lopo_summary.json](chbmit/results/compact_lopo_summary.json), [compact_continuous_summary.json](chbmit/results/compact_continuous_summary.json)):

| Unseen Test Patient | Balanced LOPO Acc / F1 (`0.5`) | Continuous Hours | Continuous Acc | Sens / Recall | Spec | Continuous ROC-AUC | Raw FP/hr | **Smoothed FP/hr (3-of-5)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `chb01` | 0.9009 / 0.8731 | 9.5 h | **98.48%** | 85.22% | **98.66%** | 0.9842 | 24.07 | **2.10** |
| `chb02` | 0.9511 / 0.9399 | 9.2 h | **98.81%** | **95.56%** | **98.82%** | **0.9923** | 21.17 | **1.95** |
| `chb03` | 0.8248 / 0.7212 | 9.9 h | **99.19%** | 56.67% | **99.70%** | 0.9893 | 5.47 | **0.61** |
| `chb05` | 0.8287 / 0.8215 | 9.8 h | 77.08% | **98.61%** | 76.73% | 0.9882 | 418.79 | 44.12 |
| `chb07` | 0.9187 / 0.8994 | 31.6 h | **96.01%** | **91.02%** | **96.03%** | 0.9474 | 71.54 | 7.66 |
| `chb08` | 0.7902 / 0.6887 | 9.7 h | **94.26%** | 58.03% | **95.23%** | 0.8677 | 85.88 | 9.45 |
| `chb09` | 0.6529 / 0.6971 | 35.7 h | 40.36% | **100.00%** | 40.22% | 0.9558 | 1076.01 | 76.72 |
| `chb10` | 0.8878 / 0.8721 | 19.9 h | 80.99% | **95.74%** | 80.89% | 0.9747 | 344.00 | 36.21 |
| `chb11` | 0.9116 / 0.8784 | 9.6 h | **97.09%** | 79.85% | **97.50%** | 0.9637 | 44.97 | **5.54** |
| **Mean ± Std** | **0.8518 / 0.8213** | **144.95 h total** | **86.92% ± 18.15%** | **84.52% ± 15.73%** | **87.09% ± 18.34%** | **0.9626 ± 0.0367** | **232.43** | **20.48 ± 24.84** |

> **Key Scientific Findings from Real LOPO Ablations:**
> 1. **Compact (`d=64, L=2`) vs. Full (`d=128, L=3`) Conformer:** Compact (`134,772` params, `3.166M` MACs) is **5.7× smaller and 5.7× fewer MACs** than Full (`773,012` params, `17.928M` MACs), while achieving **higher LOPO ROC-AUC (`0.9615 ± 0.0392` vs. `0.9498 ± 0.0670`)** — matching the 2-layer EEG generalization sweet spot. Full `d=128` achieves slightly higher balanced accuracy (`87.02%` vs. `85.18%`) and F1 (`0.8349` vs. `0.8213`) at `thr=0.5`.
> 2. **5:1 Non-Seizure Ratio (`--non-seizure-ratio 5.0`):** Across `144.95` continuous hours, training with `5:1` non-seizure windows ([compact_ratio5_continuous_summary.json](chbmit/results/compact_ratio5_continuous_summary.json)) lifts continuous Accuracy (`86.92% → 91.99%`), Specificity (`87.09% → 92.36%`), cuts raw FP/hr by **40.8%** (`232.43 → 137.54`), and cuts `3-of-5` smoothed FP/hr by **34.3%** (`20.48 → 13.46`), bringing `chb09` (`35.7 h`) from `40.36% → 69.25%` Acc (`0.9940` AUC) and `chb05` from `77.08% → 87.65%` Acc (`chb02=0.43`, `chb03=0.51`, `chb08=0.00`, `chb11=1.99 FP/hr`).
> 3. **Disjoint-patient early stopping is essential:** Using multi-patient validation sharing the 8 training patients (`fold_chb01`) caused early stopping to wait until Epoch 30 and dropped `chb01` test ROC-AUC from **`0.9683`** (Epoch 6 on disjoint validation) down to **`0.8189`**.
> 4. **Fixed `0.5` beats 1-patient validation thresholding & global norm beats per-window norm:** Tuning thresholds on 1 validation patient dropped LOPO F1 from `0.8213` to `0.7191` (`1.5:1`) and `0.8349` to `0.7359` (`d=128`), while `--norm-mode window` dropped `chb01` AUC from `0.9683` to `0.8560`.

All raw JSON summaries are saved in [chbmit/results/](chbmit/results/): [compact_lopo_summary.json](chbmit/results/compact_lopo_summary.json), [compact_continuous_summary.json](chbmit/results/compact_continuous_summary.json), [compact_ratio5_lopo_summary.json](chbmit/results/compact_ratio5_lopo_summary.json), [compact_ratio5_continuous_summary.json](chbmit/results/compact_ratio5_continuous_summary.json), and [full_d128_lopo_summary.json](chbmit/results/full_d128_lopo_summary.json).

---

## Journal-Reviewer Fixes & Architecture Changes

1. **Patient-Disjoint LOPO Split (`chbmit/split_lopo.py` + `chbmit/run_lopo.py`):**
   - Replaces the random window-level 70/15/15 split in `step05` with strict **Leave-One-Patient-Out** folds across `chb01`–`chb11` (excluding `chb04` and `chb06`), fitting `log10` + z-score normalization on the training patients only.
2. **Margin-Midpoint Threshold (`models/metrics.py`):**
   - Replaces edge-picking `f1_at_best_threshold` with `select_best_f1_threshold` (evaluates midpoints between unique validation scores and breaks ties closest to `0.5`).
3. **Architecture & XAI (`models/conformer_transformer.py`, `models/xai.py`):**
   - `TokenFeatureStem2D` (local Conv1D feature mixing + linear projection), `ConformerEncoderBlock` (optional Macaron FFN, depthwise Conv module, explicit MHSA returning `(B, H, N, N)` maps, DropPath, optional `rmsnorm`), and Gated Attention / `[CLS]` pooling with channel-importance & attention-rollout plots.
   - Use **`--compact`** (`d_model=64, nhead=4, num_layers=2, dim_feedforward=128, conv_kernel_size=5`) for the lightweight 2-layer Conformer (`134,772` params, `3.166M` MACs, `2.474 ms` CPU).
4. **Specificity, FP/hour & Complexity Logging (`models/metrics.py`):**
   - `chbmit/train_conformer.py` and `chbmit/run_lopo.py` automatically log `specificity`, `fp_per_hour`, `fp_per_hour_smoothed` (`k`-of-`m`), `params`, `macs_m`, and `latency_ms`.

---

## Quick Verification & CHB-MIT Commands

```bash
# Verify model shapes, gradients, attention normalization, and XAI plotting
python scripts/verify_models.py

# 0. Download CHB-MIT (chb01-11 excl. chb04, chb06) & extract clean 23-ch scalogram features
python chbmit/download_chbmit.py --output-dir D:/chbmit_dataset --workers 8
python chbmit/prepare_features.py --data-root D:/chbmit_dataset --output-dir D:/chbmit_features

# 1. Build 9 patient-disjoint LOPO folds
python chbmit/split_lopo.py \
  --feature-dir D:/chbmit_features \
  --output-dir D:/chbmit_lopo_folds

# 2. Train & evaluate across all 9 LOPO folds (compact 2-layer Conformer)
python chbmit/run_lopo.py \
  --lopo-dir D:/chbmit_lopo_folds \
  --output-dir outputs/chbmit_lopo_compact \
  --compact --pooling attention --stem-type conv

# 3. Measure true clinical Sensitivity, Specificity & FP/hour on full continuous EDFs
python chbmit/eval_continuous_lopo.py \
  --data-root D:/chbmit_dataset \
  --lopo-dir D:/chbmit_lopo_folds \
  --run-dir outputs/chbmit_lopo_compact

# Single-split run (e.g., if testing with existing train/validation/test .npy)
python chbmit/train_conformer.py --feature-dir /path/to/scalogram_features --pooling attention
```

---

## Roadmap

- [x] Consolidate CHB-MIT (`step01`–`step06`) baseline, Optuna, and Stage-2 SNN scripts + metrics
- [x] Fix validation threshold selection (`models/metrics.py`)
- [x] Build strict 9-patient LOPO fold generator & multi-fold aggregator (`chbmit/split_lopo.py`, `chbmit/run_lopo.py`)
- [x] Measure exact Params, MACs, and single-window CPU latency across baseline and Conformer variants
- [x] Add `specificity`, `fp_per_hour` (raw + `k`-of-`m` smoothed), `macs_m`, and `latency_ms` logging (`models/metrics.py`, `chbmit/train_conformer.py`)
- [x] Run 9-fold LOPO Compact Conformer training + 144.95 h continuous EDF evaluation on `chb01`–`chb11` (excl. `chb04`, `chb06`)
- [x] Reduce continuous `chb05`/`chb09`/`chb10` FP/hr via imbalanced training prior (`--non-seizure-ratio 5.0`) + run `d=128` vs `--compact` (`d=64`) 9-fold LOPO ablation (no Graph)
- [ ] Optional: add **Patient-Invariant GRL** or **Frequency-Prompt** loss on `5:1` to eliminate remaining `chb09`/`chb05` logit offset without sacrificing `chb03`/`chb08` recall
- [ ] Optional: `rmsnorm` + INT8 QAT export for PYNQ-Z2 FPGA comparison against `eeg_hls_transformer`
