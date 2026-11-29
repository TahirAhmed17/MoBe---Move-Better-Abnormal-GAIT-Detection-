# Results

**Where the numbers come from:**
- **Software results:** the Google Colab run of 2026-11-25 (Python 3.13.18, TensorFlow 2.21.0,
  numpy 2.4.6). Their sources are `outputs/results.json` and the CSVs in `outputs/`.
- **Hardware results:** the board test of 2026-11-27. Their sources are the logs in
  `results/hardware/`.
- **Hand-over checks:** run on 2026-11-29.

Nothing here comes from real abnormal gait.

## 1. Dataset and windows

| Item | Value |
|---|---|
| Recordings / participants | 169 / 58 (S53 excluded → 166 recordings, 57 participants used) |
| Windows | 19,461 (dev 16,419, test 3,042) |
| Median stride period | 1.50 s (0.5 m/s), 1.25 s (0.75 m/s), 1.12 s (1.0 m/s) |

## 2. Architecture experiment (validation participants, fold 0)

From `outputs/architecture_experiment.csv`; AUCs are over the 11 synthetic perturbations.

| Configuration | Params | Val. MSE | Mean AUC | Min AUC |
|---|---|---|---|---|
| ratio, dense 64-16 | 14,576 | 0.2227 | 0.678 | 0.299 |
| log, dense 64-16 | 14,576 | 0.1173 | 0.740 | 0.366 |
| log, dense 64-8 | 13,544 | 0.1686 | 0.777 | 0.385 |
| log, dense 32-8 | 6,824 | 0.1719 | 0.738 | 0.383 |
| **log, conv1d 8 (selected)** | **3,739** | 0.1934 | **0.801** | **0.396** |
| log, dense 64-8, 64-sample window | 25,928 | 0.2096 | 0.762 | 0.375 |

## 3. Healthy recordings

| Metric | Value |
|---|---|
| CV held-out MSE | 0.1573 ± 0.0219 (train 0.1406) |
| Threshold (99th pct of out-of-fold errors) | float 0.547027, INT8 0.546828 |
| False-alarm rate, dev (cross-validated) | 1.0 %; per fold 2.41, 2.29, 0.03, 0.00, 0.13 % |
| **False-alarm rate, 9 test participants** | **0.0 %** float, **0.0 %** INT8; 0.0 % for every test participant |
| Test median error by speed | 0.143 (0.5 m/s), 0.124 (0.75 m/s), 0.136 (1.0 m/s) |
| Dev (CV) false alarms by speed | 1.35 % (0.5), 0.07 % (0.75), 1.61 % (1.0) |

**Interpretation:**
- The detector generalises to unseen healthy people: no test window crossed the threshold.
- The development folds show that some healthy participants do produce occasional false alarms, up to
  2.4 % of windows in one fold. A 1 % rate is expected by construction of a 99th-percentile threshold.

Figures: `06_error_distribution.png`, `07_error_by_participant_and_speed.png`,
`08_reconstruction_examples.png`.

## 4. Synthetic anomalies (SYNTHETIC: test participants with artificial perturbations)

| Perturbation | Float flagged % | Float AUC | INT8 flagged % | INT8 AUC |
|---|---|---|---|---|
| none (clean healthy) | 0.0 | | 0.0 | |
| amplitude × 1.5 (all) | 1.42 | 0.872 | 1.37 | 0.871 |
| amplitude × 2 (all) | 42.86 | 0.999 | 43.12 | 0.999 |
| amplitude × 0.67 (all) | 3.44 | 0.871 | 3.59 | 0.871 |
| R-TA × 0.5 | 1.32 | 0.808 | 1.37 | 0.806 |
| R-TA × 0.25 | 12.65 | 0.951 | 12.70 | 0.950 |
| noise σ 0.3 | 0.05 | 0.811 | 0.10 | 0.811 |
| noise σ 0.6 | 31.17 | 0.998 | 31.48 | 0.998 |
| R-GM shifted 0.3 s | 0.30 | 0.664 | 0.25 | 0.662 |
| R-GM shifted 0.6 s | 2.33 | 0.665 | 2.33 | 0.664 |
| R-TA bursts smoothed | 0.00 | 0.391 | 0.00 | 0.391 |
| L/R imbalance (1.5 / 0.6) | 3.54 | 0.884 | 3.64 | 0.886 |

**Operating points** (`outputs/operating_points_test.csv`): the percentage of test windows flagged at
three thresholds.

| Threshold percentile (value) | Clean (= false alarms) | amp × 1.5 | amp × 2 | R-TA × 0.25 | noise 0.6 | L/R imbalance |
|---|---|---|---|---|---|---|
| 95 (0.3128) | 3.7 | 29.9 | 99.4 | 64.9 | 99.0 | 37.4 |
| 97.5 (0.3758) | 0.4 | 12.1 | 94.6 | 49.4 | 91.4 | 23.9 |
| 99 (0.547) | 0.0 | 1.4 | 42.9 | 12.7 | 31.2 | 3.5 |

**Interpretation:**
- **Large amplitude or noise changes** are separable: AUC ≥ 0.95.
- **Moderate changes** (×1.5, ×0.67, L/R imbalance) are ranked well (AUC ≈ 0.87–0.89), but few
  windows cross the strict 99th-percentile threshold.
- **Timing shifts** are hard: AUC ≈ 0.66.
- **Smoothed tibialis bursts** have AUC < 0.5. The reconstruction error goes *down*, because a smoother
  signal is easier to reconstruct. This kind of deviation is not detectable with this error score.
- **Choosing a threshold** is a false-alarm vs sensitivity trade-off. At the 95th percentile,
  sensitivity rises sharply, at the cost of 3.7 % false alarms on healthy test data.

None of this shows how the detector would behave on real pathological gait.

Figures: `09_synthetic_anomaly_detection.png`, `10_synthetic_example_timeline.png`.

## 5. Model size and quantisation

| Item | Value |
|---|---|
| Parameters / MACs | 3,739 / 16,128 |
| TFLite float32 | 21,260 B (20.8 KiB) |
| **TFLite INT8** | **15,280 B (14.9 KiB)** |
| Float vs INT8 error correlation | 0.99977 |
| Decision agreement | 100.0 % of test windows |

## 6. Embedded results (NPG Lite, ESP32-C6FH4, 2026-11-27, **no electrodes attached**)

Evidence: `results/hardware/flash_log_2026-11-27.txt` and `results/hardware/boot_log_2026-11-27.log`
(25 s from reset). The board's MAC and BLE addresses are redacted in both logs.

| Test | Result |
|---|---|
| Flash | Bootloader, partition table and app written; 3/3 regions "Hash of data verified" |
| Boot, BLE initialisation | Clean boot; NimBLE started and advertising (BLE streaming to the Chords app NOT tested) |
| Model load | int8 [1,32,3] in and out; quantisation matches `emg_model_params.h`: yes; arena 3,740 / 16,384 B |
| Self-test, 4 real test windows | Device MSE = Python MSE within ≤ 9e-8; all NORMAL as expected |
| Self-test, synthetic ×2 window | MSE 0.496992 → NORMAL (expected NORMAL) |
| Self-test, synthetic ×4 window | MSE 1.824222 vs Python 1.823798 (INT8 rounding) → ANOMALY (expected) |
| Self-test, flat window | MSE 0.002451 → NORMAL (expected) |
| Inference time | 8,160–8,797 µs per window |
| ADC rate | 499.98–500.00 samples/s per channel (four 5 s reports) |
| Data integrity (20 s) | 0 read errors, 0 channel-order errors, 0 pool overflows, 0 queue drops; max frame time 511 µs |
| Calibration and inference loop | Mechanically working: one window every ~0.5 s, MSE 0.035–0.040 → NORMAL |

**What the hardware results do NOT show:**
- **The calibration was not valid.** No electrodes were attached and nobody was walking. About 94–97 %
  of the signal power above 20 Hz was 50/100/150 Hz mains interference.
- **The NORMAL results say nothing about gait.** They followed that invalid calibration.
- **Untested:** the red LED on a real anomaly, walking, and any electrode signal.

## 7. Hand-over verification (2026-11-29)

| Check | Result |
|---|---|
| Notebook outputs | 28/28 code cells executed in order, no error outputs |
| `scripts/export_script.py` vs committed `emg_gait_tinyml.py` | Byte-identical |
| `scripts/build_notebook.py` cell sources vs executed notebook | Identical (56 cells) |
| Python syntax (`py_compile`) of all `.py` files | OK |
| Load the Keras, float32 and INT8 models (TF 2.21.0, Python 3.11.4) | OK; shapes [1,32,3] → [1,32,3]; 3,739 parameters |
| INT8 model on `emg_test_vector.h` | MSE 0.1347865 (expected 0.134786) |
| Model files vs firmware headers | SHA-256 identical: `emg_model_data.h` `a91214da…`, `emg_model_params.h` `cc53edd1…`, `.tflite` `85612b05…` |
| Firmware host test (C pipeline vs Python golden data) | 15/15 PASS |
| Firmware build, ESP-IDF v5.3.1, from this repository's layout | Success: app 759,600 B (0xb9730), 28 % of the partition free. `sdkconfig` and `dependencies.lock` unchanged by the build. Warnings only in the upstream `neopixel.c` (`-Wtype-limits`) and in the esp-tflite-micro component (`-Wshadow`) |
| Board flashed during hand-over | **No** |
