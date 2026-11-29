# MoBe – Move Better: Abnormal Gait Detection

**EMG-based gait anomaly detection with TinyML on an ESP32-C6.**
Three leg muscles are monitored with surface EMG. A 3,739-parameter INT8 Conv1D autoencoder,
trained only on healthy walking, runs on the microcontroller and flags walking patterns it cannot
reconstruct.

> **Project status (read this first)**
> - The machine-learning pipeline is complete and was executed end to end in Google Colab (2026-11-25).
> - The firmware is built with ESP-IDF v5.3.1 and was flashed to an NPG Lite (ESP32-C6) board on 2026-11-27.
>   On the board, the model loads, passes a 7-window self-test and runs in about 8.2–8.8 ms per window.
> - **It has not been validated with electrodes on a person, during walking, or on any real abnormal gait.**
>   All anomaly-detection results come from **synthetic perturbations** of healthy recordings.
> - MoBe is a course project and research prototype. **It is not a medical device and has no clinical validation.**

---

## Contents

1. [Introduction](#1-introduction)
2. [Technical overview](#2-technical-overview)
3. [System architecture](#3-system-architecture)
4. [Dataset](#4-dataset)
5. [Model development](#5-model-development)
6. [Results](#6-results)
7. [Repository structure](#7-repository-structure)
8. [Installation and reproduction](#8-installation-and-reproduction)
9. [Firmware: build and flash](#9-firmware-build-and-flash)
10. [Hardware setup](#10-hardware-setup)
11. [Verification status](#11-verification-status)
12. [Limitations and future work](#12-limitations-and-future-work)
13. [Troubleshooting](#13-troubleshooting)
14. [Licensing](#14-licensing)
15. [Credits and references](#15-credits-and-references)

Detailed documentation is in [`docs/`](docs/):

| Document | Content |
|---|---|
| [PROJECT_OVERVIEW](docs/PROJECT_OVERVIEW.md) | Motivation, objectives, scope |
| [SYSTEM_ARCHITECTURE](docs/SYSTEM_ARCHITECTURE.md) | Data flow from electrode to LED, and the firmware tasks |
| [DATASET](docs/DATASET.md) | PhysioNet dataset, channels, cleaning, licence |
| [METHODOLOGY](docs/METHODOLOGY.md) | Preprocessing, windowing, split, threshold, synthetic tests |
| [MODEL_DETAILS](docs/MODEL_DETAILS.md) | Architecture, training, quantisation, deployment files |
| [RESULTS](docs/RESULTS.md) | Every reported number, with its source file |
| [HARDWARE](docs/HARDWARE.md) | Board, channels, electrodes, firmware configuration, hardware tests |
| [TROUBLESHOOTING](docs/TROUBLESHOOTING.md) | Problems with Python, the notebook, the firmware and the board |
| [FILE_SELECTION](docs/FILE_SELECTION.md) | Which project files were included or excluded, and why |

---

## 1. Introduction

**Problem.** Gait deviations, such as reduced toe lift (foot drop), weak push-off or left/right asymmetry,
are visible in the timing and amplitude of leg-muscle activity. Clinical gait labs measure this with
expensive equipment. A small wearable that notices when walking deviates from a person's normal
pattern could support continuous, low-cost monitoring.

**Approach.** Abnormal-gait EMG data is scarce, so MoBe uses **anomaly detection**, not
classification:
- an autoencoder learns to reconstruct normal three-muscle activation patterns from healthy walkers;
- a window it reconstructs poorly (high mean squared error) is treated as a deviation.

**Objectives**
1. Build a reproducible preprocessing and training pipeline on a public healthy-gait EMG dataset.
2. Make the training data compatible with what the real sensor can produce.
3. Fit the model into a microcontroller (INT8, TensorFlow Lite Micro).
4. Run the complete chain on the ESP32-C6: acquisition, feature extraction, calibration, inference,
   decision and LED output.

**Key contributions**
- **Device-compatible features.** The dataset only provides mean absolute value (MAV) features, so the
  device computes the same MAV feature from raw 500 Hz EMG.
- **Per-recording calibration normalisation.** Each recording is normalised as ln(MAV / mean of the
  first 20 s), so the device can calibrate on its wearer in 20 s.
- **Participant-level evaluation.** The split is by participant, with 5-fold cross-validation. The
  threshold is fixed before the test set is looked at.
- **Small model.** A 15,280-byte full-integer INT8 model makes the same decision as the float model on
  100 % of test windows.
- **Tested on-device pipeline.** An ESP-IDF firmware whose C signal pipeline matches the Python
  reference in an automated host test, and whose on-chip inference matches Python on 7 self-test windows.

## 2. Technical overview

| Aspect | Implementation |
|---|---|
| Hardware | Upside Down Labs Neuro PlayGround (NPG) Lite Explorer: ESP32-C6FH4, 4 MB flash, 3 on-board BioAmp EMG channels, 6 NeoPixel LEDs |
| Muscles | CH1 right tibialis anterior (R-TA), CH2 right gastrocnemius medialis (R-GM), CH3 left tibialis anterior (L-TA) |
| Dataset | PhysioNet *A multimodal gait dataset…* v1.0.0, EMG MAV files: 169 recordings, 58 healthy participants, 3 treadmill speeds |
| Feature | MAV, about 16 Hz (dataset 16.05 Hz; device 500 Hz / 31 = 16.13 Hz) |
| Normalisation | x = ln(clip(MAV / calibration mean, 0.05, 20)) per channel; calibration mean = first 20 s |
| Model input | 32 × 3 window (about 2 s), a new window every 8 samples (75 % overlap) |
| Model | Conv1D autoencoder, 3,739 parameters, 16,128 multiply-accumulates |
| Anomaly score | Mean squared reconstruction error over the 96 values |
| Threshold | 99th percentile of cross-validated errors on healthy development participants: **0.546828** (INT8 model) |
| Optimisation | Full-integer INT8 post-training quantisation: 15,280 B (float32 TFLite: 21,260 B) |
| Embedded stack | ESP-IDF v5.3.1, `espressif/esp-tflite-micro` 1.4.3, `espressif/esp-nn` 1.5.0 |
| Output | LEDs: blue = calibrating, green = NORMAL, red = ANOMALY. Serial log with MSE per window |

## 3. System architecture

```mermaid
flowchart LR
    subgraph Training["Training (Python / Colab)"]
        D[PhysioNet EMG MAV CSVs<br/>169 recordings] --> C[Select R-TA, R-GM, L-TA<br/>trim padding, quality screen]
        C --> N1["ln(MAV / first-20 s mean)<br/>clip 0.05..20"]
        N1 --> W1[32×3 windows, step 8]
        W1 --> T[Conv1D autoencoder<br/>5-fold participant CV]
        T --> TH[Threshold = 99th pct<br/>of out-of-fold errors]
        T --> Q[INT8 TFLite<br/>15,280 B]
        Q --> H[C headers:<br/>model data + params]
        TH --> H
    end
    subgraph Device["NPG Lite / ESP32-C6 firmware"]
        E[3 EMG electrode pairs + REF] --> A[BioAmp → ADC1 ch 0-2<br/>500 Hz, DMA]
        A --> F[20 Hz high-pass → abs<br/>→ mean of 31 = MAV]
        F --> CAL[Settle 1 s, then 20 s<br/>calibration mean]
        CAL --> N2["ln(clip(MAV / cal, 0.05, 20))"]
        N2 --> W2[32×3 rolling window<br/>every 8 MAV ≈ 0.5 s]
        W2 --> I[TFLite-Micro INT8<br/>inference ≈ 8.5 ms]
        I --> M[MSE vs input]
        M --> DEC{MSE > 0.546828?}
        DEC -- yes --> R[ANOMALY<br/>red LEDs]
        DEC -- no --> G[NORMAL<br/>green LEDs]
    end
    H -. compiled into .-> I
```

The full data flow, the firmware task structure and the timing are in
[docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md).

## 4. Dataset

- **Source:** Katmah R. *et al.* (2026). *A multimodal gait dataset of brain activity, muscle activity,
  kinematics and ground forces in young adults* (version 1.0.0). PhysioNet.
  https://doi.org/10.13026/r0ea-7161
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0), open access.
- **Used modality:** EMG only (`Dataset/EMG_Data/EMG_S<id>_<speed>.csv`).
  - Each file has a timestamp column plus 12 muscle MAV columns (volts), at 16.05 Hz.
  - Speeds are 0.5, 0.75 and 1.0 m/s.
  - 169 files from 58 participants. 8 recordings are missing in the source dataset, including all of S50.
- **Selected channels:** column 1 (R-TA), column 7 (R-GM) and column 2 (L-TA), matching the NPG Lite
  electrode plan.
- **Cleaning:**
  - trailing zero-padding rows are trimmed;
  - a robust z-score quality screen (|z| > 5 on log-mean amplitude) excludes participant S53
    (3 recordings).
- **Split (by participant, seed 42):**
  - 9 test participants, never used for any decision;
  - 48 development participants in 5 cross-validation folds.

The raw CSVs are **not** in this repository. The notebook downloads them (about 47 MB) from PhysioNet.
[`data/emg_filelist.txt`](data/emg_filelist.txt) lists the expected files. The derived
`outputs/preprocessed_windows.npz` is included under CC BY 4.0 with attribution; see
[docs/DATASET.md](docs/DATASET.md).

## 5. Model development

| Item | Value |
|---|---|
| Architecture | Conv1D(8, k5, s2) → Conv1D(16, k5, s2) → Flatten → Dense(8) → Dense(128) → Reshape(8, 16) → Conv1DTranspose(8, k5, s2) → Conv1DTranspose(3, k5, s2) |
| Input / output | `[32, 3]` / `[32, 3]` (float model); `int8 [1, 32, 3]` / `int8 [1, 32, 3]` (deployed model) |
| Parameters | 3,739 |
| Selection | Chosen from 6 configurations by **validation** AUC on synthetic perturbations (fold-0 validation participants only); see `outputs/architecture_experiment.csv` |
| Loss / optimiser | MSE; Adam, learning rate 0.003, ReduceLROnPlateau (factor 0.5, patience 10) |
| Training | 150 epochs, batch 128, seed 42; 5-fold participant cross-validation, then a final model on all 48 development participants |
| Threshold | 99th percentile of the out-of-fold errors: 0.547027 (float), **0.546828 (INT8, used on the device)** |
| Quantisation | Full-integer post-training quantisation with a 1,000-window representative set. Input scale/zero point 0.020054603 / 4; output 0.015232063 / 3 |
| TFLite-Micro ops | CONV_2D, FULLY_CONNECTED, RESHAPE, TRANSPOSE_CONV |
| Size | INT8 15,280 B (14.9 KiB); float32 21,260 B; Keras 94,092 B |
| On-chip inference | 8.16–8.80 ms per window; tensor arena 3,740 of 16,384 bytes used |

Details: [docs/MODEL_DETAILS.md](docs/MODEL_DETAILS.md) and [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## 6. Results

All values come from the Colab run of 2026-11-25 (`outputs/results.json`) or the hardware logs
(`results/hardware/`).

**Healthy data (real recordings)**

| Metric | Value |
|---|---|
| Cross-validated held-out MSE (48 dev participants) | 0.1573 ± 0.0219 (train 0.1406) |
| False-alarm rate, dev, cross-validated | 1.0 % of windows (per fold 0.0–2.4 %) |
| **False-alarm rate, 9 unseen test participants** | **0.0 %** (float and INT8) |
| Float vs INT8: error correlation / same decision | 0.99977 / 100.0 % |

**Synthetic anomalies (artificial perturbations of the test participants, NOT real abnormal gait)**

| Perturbation | Flagged (INT8) | ROC AUC (INT8) |
|---|---|---|
| Amplitude × 2 (all channels) | 43.1 % | 0.999 |
| Noise σ 0.6 | 31.5 % | 0.998 |
| R-TA × 0.25 (simulated weak toe lift) | 12.7 % | 0.950 |
| L/R imbalance (1.5 / 0.6) | 3.6 % | 0.886 |
| Amplitude × 1.5 | 1.4 % | 0.871 |
| R-GM shifted 0.3 s (timing) | 0.3 % | 0.662 |
| R-TA bursts smoothed | 0.0 % | 0.391 (not detected) |

**How to read this:**
- At the 99th-percentile threshold the detector is conservative. It almost never raises false alarms
  on healthy people, but it catches only large deviations.
- Timing changes and smoothed bursts are essentially invisible to it.
- `outputs/operating_points_test.csv` shows the trade-off at lower thresholds. At the 95th percentile,
  for example, 3.7 % false alarms and 64.9 % of R-TA × 0.25 windows are flagged.

**Embedded results (2026-11-27, board without electrodes):**
- 7/7 on-chip self-test windows matched Python (MSE difference ≤ 9e-8 on real windows).
- ADC sampling ran at 499.98–500.00 samples/s per channel with 0 dropped samples.
- The firmware app is 759,600 B (72 % of the 1 MB partition).

The full results are in [docs/RESULTS.md](docs/RESULTS.md).

## 7. Repository structure

```
.
├── README.md                       this file
├── LICENSE                         MIT (everything except firmware/esp-idf/)
├── requirements.txt                Python dependencies (Colab-verified versions)
├── EMG_Gait_Anomaly_TinyML.ipynb   FINAL notebook, executed in Colab with all outputs (17 sections)
├── emg_gait_tinyml.py              the notebook's code as a plain script (generated, identical code)
├── scripts/
│   ├── build_notebook.py           source that generates the notebook (overwrites it, see 8.5)
│   ├── export_script.py            regenerates emg_gait_tinyml.py from the notebook
│   └── run_notebook.py             executes a notebook headlessly (nbclient)
├── data/emg_filelist.txt           list of the 169 PhysioNet files (the CSVs are downloaded, not stored)
├── outputs/                        everything the notebook produced in the Colab run
│   ├── models/                     emg_autoencoder.keras, *_float32.tflite, *_int8.tflite
│   ├── deployment/                 INT8 .tflite + C headers + deployment_spec.json (firmware inputs)
│   ├── figures/                    11 figures (01–11)
│   ├── results.json, summary.csv   all reported numbers
│   ├── *.csv                       per-recording errors, split, quality screen, experiments
│   └── preprocessed_windows.npz    preprocessed windows (derived from the CC BY 4.0 dataset)
├── firmware/
│   ├── README.md                   what this firmware is and where it comes from
│   └── esp-idf/                    ESP-IDF v5.3.1 project for the NPG Lite (GPL-3.0, upstream-derived)
│       ├── CMakeLists.txt, sdkconfig, dependencies.lock
│       ├── main/                   main.c, emg_pipeline.c/h, emg_model.cc/h, model headers, BLE, LEDs
│       ├── tools/                  host test + golden data, reference generator, serial tools
│       ├── test/                   upstream BLE data logger
│       └── CHANGELOG_EMG.md        every change made to the upstream firmware
├── results/hardware/               flash and boot logs from the 2026-11-27 board test
└── docs/                           detailed documentation; docs/academic/ has the report and proposal
```

## 8. Installation and reproduction

### 8.1 Clone

```bash
git clone https://github.com/TahirAhmed17/MoBe---Move-Better-Abnormal-GAIT-Detection-.git MoBe
cd MoBe
```

### 8.2 Option A: Google Colab (the reference environment)

1. Open `EMG_Gait_Anomaly_TinyML.ipynb` in Colab (File → Upload notebook, or open it from GitHub).
2. Run all cells (Runtime → Run all).
   - The notebook downloads the EMG data from PhysioNet into `/content/emg_tinyml/data/`.
   - It writes every output to `/content/emg_tinyml/outputs/`.
   - The last cell asks to mount Google Drive and copies the outputs there. You can decline it.

The reference run used Python 3.13.18, TensorFlow 2.21.0, numpy 2.4.6 and pandas 2.2.3. Its main
steps took about 22 minutes on a Colab CPU runtime:
- data download, 78 s;
- architecture experiment, about 7 min;
- 5-fold cross-validation, 663 s;
- final model, 131 s.

### 8.3 Option B: local Python

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook EMG_Gait_Anomaly_TinyML.ipynb      # run from the repository root
# or, without Jupyter (figures are saved, not shown):
python emg_gait_tinyml.py
```

Run from the **repository root**. The code uses `./data/` and `./outputs/` relative to the current
folder.

> **Re-running overwrites `outputs/`.** The committed `outputs/` are the reference Colab run, and the
> firmware headers belong to exactly that run. A local re-run may give a model with slightly different
> quantisation parameters (for example output zero point 2 instead of 3), because floating-point
> results differ between machines. Never combine a re-run's `.tflite` with the committed headers,
> or the other way round. Restore the reference with `git checkout -- outputs/`.

### 8.4 Use the trained model without retraining

```python
import numpy as np, tensorflow as tf
it = tf.lite.Interpreter(model_path='outputs/models/emg_autoencoder_int8.tflite')
it.allocate_tensors()
inp, out = it.get_input_details()[0], it.get_output_details()[0]
si, zi = inp['quantization']; so, zo = out['quantization']

x = np.zeros((1, 32, 3), np.float32)        # a normalised window: ln(MAV / calibration mean), oldest first
q = np.clip(np.round(x / si + zi), -128, 127).astype(np.int8)
it.set_tensor(inp['index'], q); it.invoke()
y = (it.get_tensor(out['index']).astype(np.float32) - zo) * so
mse = float(np.mean(((q.astype(np.float32) - zi) * si - y) ** 2))
print('MSE', mse, '->', 'ANOMALY' if mse > 0.546828 else 'NORMAL')
```

`outputs/deployment/emg_test_vector.h` has a real quantised test window whose expected error is
0.134786. TensorFlow 2.20+ prints a deprecation notice for `tf.lite.Interpreter`;
`from ai_edge_litert.interpreter import Interpreter` is the drop-in replacement.

### 8.5 Regenerating the notebook or script

- `python scripts/export_script.py` regenerates `emg_gait_tinyml.py` from the notebook. The committed
  script is byte-identical to that output.
- `python scripts/build_notebook.py` regenerates an **unexecuted** notebook from its cell list. It
  **overwrites** `EMG_Gait_Anomaly_TinyML.ipynb` and removes the Colab outputs, so use it only when
  you intend to change and re-run the notebook.

## 9. Firmware: build and flash

Requirements:
- ESP-IDF **v5.3.1**, target `esp32c6`;
- the components `espressif/esp-tflite-micro` 1.4.3 and `espressif/esp-nn` 1.5.0. The ESP Component
  Manager downloads them on the first build (pinned in `main/idf_component.yml` and `dependencies.lock`).

```bash
cd firmware/esp-idf
. $HOME/esp/esp-idf-v5.3.1/export.sh     # adjust to where ESP-IDF v5.3.1 is installed
idf.py build                              # sdkconfig already targets esp32c6 with 4 MB flash
idf.py -p <PORT> flash monitor            # PORT e.g. /dev/cu.usbmodem101 (macOS), /dev/ttyACM0 (Linux), COM5 (Windows)
```

The build produces `build/NPG-Lite-IDF-Firmware.bin` (about 760 kB). The app goes into a 1 MB factory
partition.

> **Flashing overwrites the board's existing firmware.** Back it up first if you may want it back:
> `python -m esptool --chip esp32c6 -p <PORT> read_flash 0 0x400000 backup.bin`.

**Firmware host test** (checks the C pipeline against the Python reference on your computer, no board
needed):

```bash
cd firmware/esp-idf
cc -std=c11 -O2 -Wall -Wextra -Imain/include tools/host_test/host_test.c main/src/emg_pipeline.c -lm -o emg_host_test
./emg_host_test                                  # run from firmware/esp-idf; expected: "HOST TEST SUMMARY: ALL PASSED (0 failures)"
```

## 10. Hardware setup

| Item | Value |
|---|---|
| Board | Upside Down Labs NPG Lite Explorer (ESP32-C6FH4 rev v0.1, single core 160 MHz, 4 MB flash, USB-Serial/JTAG) |
| EMG inputs | On-board BioAmp channels CH1, CH2, CH3 → ESP32-C6 ADC1 channels 0, 1, 2 (12-bit, 12 dB attenuation, 500 Hz each) |
| Battery sense | ADC1 channel 6; LED 5 turns red below 5 % |
| LEDs | 6 NeoPixels on GPIO 15; LEDs 0–4 show the status |
| Power | USB, or the board's battery (3.92 V was measured during the test) |

| Channel | Muscle | Electrode placement (planned protocol) |
|---|---|---|
| CH1 | Right tibialis anterior | Outer front of the right shin, about 4 finger-widths below the knee, 2 cm apart along the muscle |
| CH2 | Right gastrocnemius medialis | Bulk of the inner calf, along the muscle, 2 cm apart |
| CH3 | Left tibialis anterior | Same as CH1, left leg |
| REF | Reference | Bony spot, for example the outer ankle bone or the kneecap |

**Using it:**
1. Attach the electrodes and start walking.
2. Reset or power the board. The LEDs are **blue** for about 22 s: 1 s settle, 20 s calibration
   walking, then the first window.
3. After that, **green** = NORMAL and **red** = ANOMALY.
4. Calibration is kept in RAM only and repeats at every reset.

**Yellow** means calibration failed (a channel has no signal). **Magenta** means a model error.

See [docs/HARDWARE.md](docs/HARDWARE.md) for the serial log format and test procedures.

## 11. Verification status

| Level | Status | Evidence |
|---|---|---|
| Notebook execution | **Passed** (Colab, 2026-11-25): 28/28 code cells, no errors | Outputs embedded in the notebook |
| Script ↔ notebook consistency | **Passed**: `export_script.py` output is byte-identical to `emg_gait_tinyml.py`; `build_notebook.py` cell sources are identical to the executed notebook | Hand-over check, 2026-11-29 |
| Model loading and inference | **Passed**: Keras, float32 and INT8 models load; INT8 test vector MSE 0.1347865 (expected 0.134786) | Hand-over check, 2026-11-29 |
| Model ↔ firmware headers | **Passed**: SHA-256 identical (`outputs/deployment/` vs `firmware/esp-idf/main/include/`); the firmware also checks the quantisation at boot | Hand-over check; boot log |
| Firmware C pipeline (host test) | **Passed** 15/15 | Hand-over check, 2026-11-29 |
| Firmware compilation | **Passed** with ESP-IDF v5.3.1 from this repository layout | Hand-over rebuild, 2026-11-29 |
| On-chip model self-test | **Passed** 7/7 (2026-11-27) | `results/hardware/boot_log_2026-11-27.log` |
| ADC rate, dropped samples, inference timing | **Passed** without electrodes (2026-11-27) | boot log |
| Electrodes on a person, walking, red LED, real abnormal gait | **NOT TESTED** | none |

## 12. Limitations and future work

**Limitations**
- **No real abnormal gait.**
  - Training and evaluation use healthy young adults only.
  - Anomaly sensitivity is measured on synthetic perturbations only.
  - Real pathological gait may look different.
- **No physical validation yet.**
  - The board has not been tested with electrodes, walking or a valid calibration.
  - Without electrodes, 94–97 % of the signal above 20 Hz was 50 Hz mains interference.
- **Sensor domain gap.** The dataset was recorded with Delsys Trigno sensors on a treadmill. The NPG
  Lite's analogue front end, electrodes and overground walking differ, so the device's MAV values will
  not match the dataset's units.
  - The calibration normalisation removes the scale difference.
  - It does not remove differences in noise or in the shape of the signal.
- **Conservative threshold.** At the 99th percentile, only large deviations are flagged. Timing-only
  deviations are hard to detect (AUC 0.66), and smoothed bursts are not detected at all (AUC 0.39).
- **Calibration assumption.** The first 20 s of walking are assumed to be normal for the wearer.
- **Not a medical device.** No clinical claims are made.

**Future work**
1. Electrode tests and a valid calibration on the board. If mains interference dominates, consider a
   50 Hz notch filter; that changes the preprocessing and needs re-validation against the Python
   reference.
2. Walking tests and clearly labelled simulated deviations (foot slap, toe walking, limp).
3. Real abnormal-gait EMG data for validation.
4. Per-user threshold adaptation; gait-cycle-aware features; BLE reporting to a phone app.

## 13. Troubleshooting

Quick answers:

| Problem | Fix |
|---|---|
| `ImportError: No TFLite interpreter` | `pip install ai-edge-litert` |
| Python crashes or hangs on macOS when importing pandas + TensorFlow | The notebook sets `sys.modules['pyarrow'] = None` on macOS. Keep that line |
| Assertion "unexpected number of EMG files" | Interrupted download: delete `data/EMG_Data/` and re-run |
| Firmware: component download fails | Needs internet on the first build. On macOS with python.org Python, `export SSL_CERT_FILE=/etc/ssl/cert.pem` first |
| Board LEDs magenta | Model/header mismatch or allocation failure. Check the `EMG_MODEL` lines in the serial log |

More: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## 14. Licensing

| Part | Licence |
|---|---|
| Repository (notebook, scripts, documentation, models, results) | MIT, see [`LICENSE`](LICENSE) |
| `firmware/esp-idf/` | **GPL-3.0**, see [`firmware/esp-idf/LICENSE`](firmware/esp-idf/LICENSE). It is a modified version of [upsidedownlabs/NPG-Lite-IDF-Firmware](https://github.com/upsidedownlabs/NPG-Lite-IDF-Firmware); the modifications are listed in `CHANGELOG_EMG.md` |
| Data-derived files (`outputs/preprocessed_windows.npz`, and the figures and CSVs computed from the dataset) | Derived from a CC BY 4.0 dataset; attribution below. The original data is not redistributed here |

The firmware compiles in `emg_model_data.h`, the trained model as a C array generated by this
project's notebook. The firmware binary as a whole is distributed under GPL-3.0.

## 15. Credits and references

**Team** (as listed in the course report, `docs/academic/project_report.pdf`): Mansi, Tahir, Shreya,
Sai Nandan. CDS 303 – TinyML course project.

**Dataset**
- Katmah, R., AlShehhi, A., Kosaji, D., Al-Rahmani, N., Abdullah, M., Hulleck, A. A. V., & Khalaf, K.
  (2026). *A multimodal gait dataset of brain activity, muscle activity, kinematics and ground forces in
  young adults* (version 1.0.0). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/r0ea-7161
  (CC BY 4.0).
  - Changes made by this project: only the EMG files are used, with 3 of the 12 channels, cleaned,
    normalised and windowed as described in `docs/METHODOLOGY.md`.
- Standard PhysioNet citation: Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C.,
  Mark, R., ... & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new
  research resource for complex physiologic signals. *Circulation*, 101(23), e215–e220.

**Firmware and hardware**
- [Upside Down Labs](https://github.com/upsidedownlabs) for the NPG Lite hardware and the
  [NPG-Lite-IDF-Firmware](https://github.com/upsidedownlabs/NPG-Lite-IDF-Firmware) base firmware
  (GPL-3.0), including BLE streaming, the ADC set-up and the NeoPixel driver.
- Espressif: ESP-IDF, [esp-tflite-micro](https://github.com/espressif/esp-tflite-micro),
  [esp-nn](https://github.com/espressif/esp-nn).

**Software:** TensorFlow / Keras / TensorFlow Lite (LiteRT), NumPy, pandas, scikit-learn, Matplotlib,
Google Colab.
