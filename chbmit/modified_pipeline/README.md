# Modified Transformer Encoder Pipeline (Figure 9 Steps 1-5)

This folder reproduces the exact **Step 1 -> Step 5** CHB-MIT pipeline (`chb01`–`chb11`, excluding `chb04` and `chb06`) up to **Best Optimized Transformer Model** while replacing only the internals of `TransformerEncoderClassifier` (no Conformer CNN stem, no Graph Neural Network).

## Files

| Step | Script | Role |
| :--- | :--- | :--- |
| Model | `modified_transformer.py` | `ModifiedTransformerEncoderClassifier` (DSRT SE gate + RMSNorm + SwiGLU/GEGLU/ReLU² + Inter-Channel Attention Bias + DropPath + SleepConFormer SCE gate + DBConformer Channel Attention Pooling) |
| Step 1 | `step01_split_chbmit_patients.py` | Per-patient deterministic 70/15/15 EDF split (`edf_manifest.csv`) |
| Step 2 | `step02_generate_4s_windows.py` | 4 s windows @ 256 Hz (50% overlap), canonical 23 EEG channels, fixed numbered/unnumbered summary parser |
| Step 3 | `step03_balance_train_only.py` | Training-only non-seizure:seizure balancing (default `1.5:1` / configurable) |
| Step 4 | `step04_extract_scalogram_features.py` | Vectorized `(23, 32)` Morlet CWT scalogram extraction (`balanced_train`, plus optional `validation_edf` & `test_edf`) |
| Utils | `pipeline_utils.py` | Split normalization (`log10` + train-only z-score), midpoint F1 thresholding, metrics, MACs/latency, XAI plot |
| Step 5a | `step05_train_modified_transformer.py` | Direct training without Optuna |
| Step 5b | `step05_optuna_modified_transformer.py` | Optuna optimization (`modified_fixed`, `full_search`, or `baseline_original` ablation mode) |

## Run Order (When Ready)

```bash
python chbmit/modified_pipeline/step01_split_chbmit_patients.py --data-root D:/chbmit_dataset
python chbmit/modified_pipeline/step02_generate_4s_windows.py
python chbmit/modified_pipeline/step03_balance_train_only.py
python chbmit/modified_pipeline/step04_extract_scalogram_features.py
python chbmit/modified_pipeline/step05_optuna_modified_transformer.py --trials 40
```

- Use `--split-mode edf_split` in Step 5 to evaluate directly on Step 1's unseen validation/test EDFs instead of the `70/15/15` split of `balanced_train`.
- Use `--search-mode baseline_original` in Step 5b to run an identical baseline comparison under the same splits.
