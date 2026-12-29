# EEG Transformer — CHB-MIT Seizure Detection (Journal Work)

Private research repository focused on **patient-disjoint epileptic seizure detection on CHB-MIT (`chb01`–`chb11`, excluding `chb04` and `chb06`; 9 patients, 23 channels, 4 s windows @ 256 Hz)** with Attention/`[CLS]` pooling, Explainable AI (XAI), and compact edge/FPGA-ready architectures.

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
│   ├── split_lopo.py              # Strict 9-patient LOPO fold builder (excl. chb04, chb06)
│   ├── run_lopo.py                # Runs train_conformer.py across all LOPO folds + mean±std
│   └── train_conformer.py         # Conformer/Transformer + Attention/CLS + XAI training script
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
| **Ours — Journal Conformer-Attn** | New (`d=128, H=4, L=3, FF=256`) | CHB-MIT Seizure | Feature Conv1D + Macaron Conformer + Gated Attn Pool + XAI + Midpoint Thr | **9-fold LOPO** (`chb01`–`11` excl. `04,06`) | *Pending LOPO* | *Pending* | *Pending* | *Pending* | 773,780 | 17.945 | 3.171 | Ready in `chbmit/train_conformer.py` |
| **Ours — Compact Attn (No-Conv / Conformer)** | Proposed Target (`d=64, H=4, L=2, FF=128`) | CHB-MIT Seizure + Edge | Compact 2-layer Transformer (`plain` / `conformer`) + Attention Pool + LOPO | **9-fold LOPO** + continuous EDFs | *Pending LOPO* | *Pending* | *Pending* | *Pending* | **75,170** / 135,028 | **1.785** / 3.171 | **0.720** / 1.842 | `<100K` param sweet spot (`plain` ready for Dual-Graph bias) |

> *`*NR*` = Not reported in paper. Existing baseline Sensitivity (`74/74 = 100.00%`) and Specificity (`109/110 = 99.09%`) come from `chbmit/results/optuna_test_metrics.json`; Stage-2 SNN Specificity (`108/110 = 98.18%`) is derived from `chbmit/results/stage2_snn_metrics.json` (`184` test windows: `74` pos, `110` neg). Neither reported continuous unbalanced **False Positives / hr**.*

---

## Journal-Reviewer Fixes & Architecture Changes

1. **Patient-Disjoint LOPO Split (`chbmit/split_lopo.py` + `chbmit/run_lopo.py`):**
   - Replaces the random window-level 70/15/15 split in `step05` with strict **Leave-One-Patient-Out** folds across `chb01`–`chb11` (excluding `chb04` and `chb06`), fitting `log10` + z-score normalization on the training patients only.
2. **Margin-Midpoint Threshold (`models/metrics.py`):**
   - Replaces edge-picking `f1_at_best_threshold` with `select_best_f1_threshold` (evaluates midpoints between unique validation scores and breaks ties closest to `0.5`).
3. **Architecture & XAI (`models/conformer_transformer.py`, `models/xai.py`):**
   - `TokenFeatureStem2D` (local Conv1D feature mixing + linear projection), `ConformerEncoderBlock` (optional Macaron FFN, depthwise Conv module, explicit MHSA returning `(B, H, N, N)` maps, DropPath, optional `rmsnorm`), and Gated Attention / `[CLS]` pooling with channel-importance & attention-rollout plots.
   - **Next planned upgrade:** **Dual-Graph Attention Bias** (static 10–20 electrode adjacency + dynamic per-window channel similarity) on the compact `d=64, L=2` backbone (`~75K` params).

---

## Quick Verification & CHB-MIT Commands

```bash
# Verify model shapes, gradients, attention normalization, and XAI plotting
python scripts/verify_models.py

# 1. Build 9 patient-disjoint LOPO folds (run where balanced_train_X/y.npy & metadata live)
python chbmit/split_lopo.py \
  --feature-dir /path/to/chbmit_scalogram/scalogram_features \
  --output-dir /path/to/chbmit_scalogram/lopo_folds

# 2. Train & evaluate across all 9 LOPO folds (compact 2-layer config)
python chbmit/run_lopo.py \
  --lopo-dir /path/to/chbmit_scalogram/lopo_folds \
  --output-dir outputs/chbmit_lopo_compact \
  --d-model 64 --nhead 4 --num-layers 2 --dim-feedforward 128 \
  --pooling attention --stem-type conv

# Single-split run (e.g., if testing with existing train/validation/test .npy)
python chbmit/train_conformer.py --feature-dir /path/to/scalogram_features --pooling attention
```

---

## Roadmap

- [x] Consolidate CHB-MIT (`step01`–`step06`) baseline, Optuna, and Stage-2 SNN scripts + metrics
- [x] Fix validation threshold selection (`models/metrics.py`)
- [x] Build strict 9-patient LOPO fold generator & multi-fold aggregator (`chbmit/split_lopo.py`, `chbmit/run_lopo.py`)
- [x] Measure exact Params, MACs, and single-window CPU latency across baseline and compact variants
- [ ] Add **Dual-Graph Attention Bias** (10–20 anatomy + dynamic connectivity) to `models/conformer_transformer.py`
- [ ] Add `compute_fp_per_hour()` on continuous unbalanced test EDFs (raw + `k`-of-`m` event smoothing)
- [ ] Run 9-fold LOPO training on the full `chb01`–`chb11` (excl. `chb04`, `chb06`) dataset & fill the pending table cells
- [ ] Optional: `rmsnorm` + INT8 QAT export for PYNQ-Z2 FPGA comparison against `eeg_hls_transformer`
