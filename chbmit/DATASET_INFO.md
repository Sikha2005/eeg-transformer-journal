# CHB-MIT Scalp EEG Database Subset (`chb01`–`chb11`, excl. `chb04` & `chb06`)

Source: **PhysioNet CHB-MIT Scalp EEG Database v1.0.0**  
URL: https://physionet.org/content/chbmit/1.0.0/  
DOI: `10.13026/C2K01R` · License: Open Data Commons Attribution License v1.0 (ODC-By 1.0)

## Citations
- **Database:** Guttag, J. (2010). *CHB-MIT Scalp EEG Database (version 1.0.0)*. PhysioNet. https://doi.org/10.13026/C2K01R
- **Original Study:** Shoeb, A. (2009). *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment*. PhD Thesis, MIT. (ICML 2010 / Epilepsy & Behavior 2004).

---

## Recording & Signal Specifications
- **Population:** Pediatric subjects with intractable epilepsy monitored at Children's Hospital Boston following anti-seizure medication withdrawal.
- **Sampling rate:** `256 Hz`, `16-bit` resolution, International 10–20 bipolar montage.
- **Segment durations:** Most `.edf` files are `1 hour`; `chb10` files are mostly `2 hours`; `chb07` and `chb09` files are mostly `4 hours` (occasionally shorter when seizures occur).
- **Canonical 23 EEG channels:**
  `FP1-F7`, `F7-T7`, `T7-P7`, `P7-O1`, `FP1-F3`, `F3-C3`, `C3-P3`, `P3-O1`, `FP2-F4`, `F4-C4`, `C4-P4`, `P4-O2`, `FP2-F8`, `F8-T8`, `T8-P8`, `P8-O2`, `FZ-CZ`, `CZ-PZ`, `P7-T7`, `T7-FT9`, `FT9-FT10`, `FT10-T8`, `T8-P8` *(22 unique names; `T8-P8` appears twice in PhysioNet EDFs)*.

---

## Selected Cohort Summary (9 Patients, 273 EDFs, 44 Seizures, 15.90 GB)

| Case | Gender | Age (yr) | EDF Files | Seizures | Total Ictal Duration (s) | Uncompressed Size | Special Channel / Summary Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `chb01` | F | 11 | 42 | 7 | 442 | 1.60 GB | Unnumbered `Seizure Start Time:` |
| `chb02` | M | 11 | 36 | 3 | 172 | 1.39 GB | Unnumbered `Seizure Start Time:` |
| `chb03` | F | 14 | 38 | 7 | 402 | 1.50 GB | Unnumbered `Seizure Start Time:` |
| `chb05` | F | 7 | 39 | 5 | 558 | 1.54 GB | Unnumbered `Seizure Start Time:` |
| `chb07` | F | 14.5 | 19 | 3 | 325 | 2.65 GB | Numbered `Seizure 1 Start Time:` |
| `chb08` | M | 3.5 | 20 | 5 | 919 | 0.79 GB | Numbered `Seizure 1 Start Time:` |
| `chb09` | F | 10 | 19 | 4 | 276 | 2.79 GB | Extra `VNS` channel (Ch 24 from `chb09_02`); `chb09_08` has typo `Seizure 1 End Time` on Seizure 2; numbered headers |
| `chb10` | M | 3 | 25 | 7 | 447 | 1.98 GB | Numbered `Seizure 1 Start Time:` |
| `chb11` | F | 12 | 35 | 3 | 806 | 1.66 GB | From `chb11_02` onward: 28 channels with 5 dummy `-` channels interspersed (Ch 5, 10, 13, 18, 23) + reordered `FZ-CZ`/`CZ-PZ`; numbered headers |
| **Total** | **6F / 3M** | **3–14.5** | **273** | **44** | **4,347 s** | **15.90 GB** | *(Excluded: `chb04` M 22, `chb06` F 1.5)* |

---

## Two Critical Preprocessing Bugs Found vs. `step02_generate_4s_windows.py`
1. **Missed 22 of 44 seizures (`chb07`–`chb11`):**
   `step02` checked `line.startswith("Seizure Start Time:")`, which only matched `chb01`, `chb02`, `chb03`, and `chb05`. Patients `chb07`–`chb11` use `Seizure 1 Start Time:` / `Seizure 2 Start Time:`, so all 22 of their seizures (2,773 s of ictal data) were silently ignored and labeled non-seizure.
2. **Channel scrambling & dummy `-` channels in `chb11`:**
   `step02` used `picks=list(range(23))`. From `chb11_02.edf` onward, 5 dummy `-` signals sit inside indices `0..22`, displacing the final 5 EEG channels (`P7-T7`..`T8-P8`) to indices `23..27` and shifting `FZ-CZ`/`CZ-PZ`. Picking channels by canonical name (excluding `-` and `VNS`) guarantees identical `(23, 1024)` ordering across all 9 patients.
