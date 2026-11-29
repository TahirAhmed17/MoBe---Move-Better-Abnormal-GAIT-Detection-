# Dataset

## Source

| Item | Value |
|---|---|
| Title | A multimodal gait dataset of brain activity, muscle activity, kinematics and ground forces in young adults |
| Version | 1.0.0 (published 2026-04-30) |
| Authors | Katmah, R., AlShehhi, A., Kosaji, D., Al-Rahmani, N., Abdullah, M., Hulleck, A. A. V., Khalaf, K. |
| Host | PhysioNet: https://physionet.org/content/multimodal-gait-dataset/1.0.0/ |
| DOI | https://doi.org/10.13026/r0ea-7161 |
| Access | Open access ("anyone can access the files, as long as they conform to the terms of the specified license") |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) |

The licence was checked on PhysioNet on 2026-11-29.

**Required citation:**
> Katmah, R., AlShehhi, A., Kosaji, D., Al-Rahmani, N., Abdullah, M., Hulleck, A. A. V., & Khalaf, K.
> (2026). A multimodal gait dataset of brain activity, muscle activity, kinematics and ground forces in
> young adults (version 1.0.0). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/r0ea-7161

Please also include the standard PhysioNet citation (Goldberger et al., 2000, *Circulation*
101(23):e215–e220).

## What MoBe uses

- **Only `Dataset/EMG_Data/`, plus `subject-info.csv`.** The EEG, kinematics and force data are not used.
- **169 CSV files `EMG_S<subject>_<speed>.csv`** from 58 participants at 0.5, 0.75 and 1.0 m/s on a
  treadmill.
- **8 recordings are missing in the source:** S3_0.75, S3_1, S8_0.5, S11_1, S43_1, S50_0.5, S50_0.75,
  S50_1. That is why there are 58 participants rather than 59.
- **Columns:** a timestamp plus 12 muscle **MAV** values in volts (Delsys Trigno).
  - The sampling interval is 0.0623 s, i.e. **16.0494 Hz**, verified from the timestamps.
  - This is a processed feature, not raw EMG.

| Model channel | Dataset column | Muscle |
|---|---|---|
| CH1 | 1 | Right tibialis anterior |
| CH2 | 7 | Right gastrocnemius medial head |
| CH3 | 2 | Left tibialis anterior |

## Cleaning and selection

1. **Trailing padding.** Rows at the end of a file where a selected channel is exactly 0 are removed.
2. **Quality screen.** For each recording and channel, the log10 of the mean amplitude is converted to
   a robust z-score (median and 1.4826 × MAD across recordings).
   - A recording with |z| > 5 on any channel is excluded.
   - Result: all three recordings of **S53** are excluded (figure `outputs/figures/02_quality_excluded_example.png`,
     table `outputs/quality_screen.csv`).
3. **Split by participant** (`numpy.random.default_rng(42)` permutation of the 57 remaining
   participants):
   - **test:** S8, S18, S19, S25, S28, S29, S48, S55, S59 (3,042 windows);
   - **development:** 48 participants (16,419 windows), in 5 folds assigned round-robin.

   See `outputs/participant_split.csv`.

## Getting the data

You don't need to download anything by hand. Notebook §3 does it:
- it lists `EMG_Data/` on PhysioNet;
- it downloads every `EMG_S*.csv`, `README.txt` and `subject-info.csv` into `data/`;
- files that already exist are skipped;
- it asserts that exactly 169 EMG files are present.

[`data/emg_filelist.txt`](../data/emg_filelist.txt) lists the expected file names.

## Redistribution in this repository

| File | Included | Reason |
|---|---|---|
| Raw `EMG_S*.csv` (~47 MB), `subject-info.csv` | **No** | Redistribution is allowed under CC BY 4.0, but it is unnecessary: the notebook downloads the exact files from the canonical source |
| `outputs/preprocessed_windows.npz` (1.8 MB) | **Yes** | Adapted material (cleaned, 3 channels, normalised, windowed). CC BY 4.0 §3(a) permits sharing adaptations with attribution and an indication of changes, both given here and in the README |
| Figures and CSVs computed from the data | Yes | Same terms |

**Contents of `preprocessed_windows.npz`** (exactly as used in the Colab run):

| Array | Shape | Content |
|---|---|---|
| `X_dev` | (16419, 32, 3) float32 | Normalised development windows |
| `X_test` | (3042, 32, 3) float32 | Normalised test windows |
| `dev_fold` | (16419,) int64 | Cross-validation fold (0–4) of each development window |

The participant of each recording is listed in `outputs/participant_split.csv`. To regenerate the
file, run notebook sections 2–9 (§9 writes it to `outputs/preprocessed_windows.npz`).

**Changes made to the original data:**
- channel subset (3 of 12);
- removal of trailing zero rows;
- exclusion of S53;
- normalisation ln(clip(MAV / first-20 s mean, 0.05, 20));
- segmentation into 32-sample windows with step 8.

The dataset authors do not endorse this project.

## Limitations of the data for this project

- **Healthy young adults only:** no pathological gait.
- **Treadmill walking at fixed speeds:** real-world walking is more varied.
- **Different hardware:**
  - the MAV was computed by the dataset's own (Delsys) processing, so the NPG Lite's MAV differs in
    units, noise and bandwidth;
  - the per-recording calibration normalisation is meant to remove the scale difference, not the
    others.
