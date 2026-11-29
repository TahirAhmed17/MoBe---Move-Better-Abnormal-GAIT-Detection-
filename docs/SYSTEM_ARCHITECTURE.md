# System architecture

The system has two halves connected by three generated files:
- **offline training** (Python, Colab);
- **on-device inference** (C/C++, ESP-IDF).

The three files are `emg_model_data.h` (the INT8 model), `emg_model_params.h` (every constant) and
`deployment_spec.json` (the same constants in machine-readable form).

```mermaid
flowchart TB
    subgraph PY["Offline: EMG_Gait_Anomaly_TinyML.ipynb"]
        P1[Download EMG_Data from PhysioNet] --> P2[Columns 1,7,2 → R-TA, R-GM, L-TA]
        P2 --> P3[Trim zero padding · quality screen excludes S53]
        P3 --> P4["x = ln(clip(MAV / mean(first 321 samples ≈ 20 s), 0.05, 20))"]
        P4 --> P5[Windows 32×3, step 8]
        P5 --> P6[Participant split: 48 dev (5 folds) / 9 test]
        P6 --> P7[Train Conv1D AE · out-of-fold errors]
        P7 --> P8[Threshold = 99th percentile]
        P7 --> P9[INT8 PTQ → .tflite]
        P8 & P9 --> P10[outputs/deployment/*.h, *.json]
    end
    subgraph FW["On device: firmware/esp-idf"]
        A0[ADC1 continuous DMA<br/>ch 0,1,2 EMG + ch 6 battery<br/>500 Hz, frames of 25] --> A1[adc_conv_task, priority 5]
        A1 --> A2[check channel id of every sample]
        A2 --> A3[per channel: biquad high-pass 20 Hz → abs → mean of 31 = MAV]
        A1 --> A4[battery check → LED 5]
        A1 --> A5[BLE notify raw samples when the app sends START]
        A3 --> Q[(FreeRTOS queue, 128 MAV)]
        Q --> B1[emg_ml_task, priority 4]
        B1 --> B2[settle: drop 16 MAV ≈ 1 s]
        B2 --> B3[calibration: mean of 323 MAV ≈ 20 s<br/>rejected if mean ≤ 0.001 or not finite]
        B3 --> B4["normalise: ln(clip(MAV/cal, 0.05, 20))"]
        B4 --> B5[rolling 32×3 window, emit every 8]
        B5 --> B6["quantise q = round(x/0.020054603)+4"]
        B6 --> B7[TFLite-Micro: CONV_2D, FC, RESHAPE, TRANSPOSE_CONV]
        B7 --> B8["MSE(x, (q_out−3)·0.015232063)"]
        B8 --> B9{> 0.546828}
        B9 -->|yes| R[ANOMALY: LEDs 0–4 red]
        B9 -->|no| G[NORMAL: LEDs 0–4 green]
    end
    P10 -. copied byte-identical .-> B7
```

## Signal-chain correspondence (training vs device)

| Step | Training (dataset) | Device | Note |
|---|---|---|---|
| Raw signal | Delsys Trigno EMG, converted to MAV by the dataset authors | NPG Lite BioAmp → 12-bit ADC at 500 Hz | Different hardware |
| MAV | Provided at 16.0494 Hz | 20 Hz 2nd-order high-pass (Q 0.7071), abs, mean of 31 samples → 16.129 Hz | Rates differ by 0.5 %; a window lasts 1.994 s (dataset) vs 1.984 s (device) |
| Start-up | n/a | First 16 MAV discarded (filter transient) | Device only |
| Calibration | First 321 samples (20 s) of each recording | First 323 samples (20 s) after settling | Same 20 s, different sample count |
| Normalisation | ln(clip(MAV/cal, 0.05, 20)) | Identical | Removes scale differences between amplifiers and electrodes |
| Window | 32 × 3, step 8, oldest first | Identical, rolling buffer | |
| Model | Float Keras for training; INT8 TFLite for evaluation | Same INT8 TFLite inside the firmware image | Byte-identical (SHA-256 `85612b05…`) |
| Score | MSE between dequantised input and output | Identical | |
| Threshold | 0.546828 (INT8) | Identical | |

The C pipeline (`main/src/emg_pipeline.c`) is pure C with no ESP-IDF dependencies. The same source is
compiled into the firmware and into the host test (`tools/host_test/host_test.c`). The host test checks
it step by step against Python-generated golden data.

## Firmware tasks and timing

| Task / component | Role | Timing (measured 2026-11-27) |
|---|---|---|
| ADC continuous driver | 4 channels × 500 Hz, DMA frames of 25 samples per channel | 499.98–500.00 samples/s per channel |
| `adc_conv_task` (priority 5) | Frame alignment, filter, MAV, battery, BLE, queue | Max frame processing time 511 µs |
| MAV queue | 128 entries (~8 s) | 0 drops in 20 s |
| `emg_ml_task` (priority 4) | Calibration, window, inference, decision, LEDs | Inference 8.16–8.80 ms per window, one window every ~0.5 s |
| Tensor arena | 16,384 B static | 3,740 B used |
| Flash | App 759,600 B in a 1 MB factory partition (72 %) | |

## LED states

| Colour (LEDs 0–4) | Meaning |
|---|---|
| Blue | Start-up, settle, 20 s calibration, until the first window (~23 s) |
| Green | Last window NORMAL |
| Red | Last window ANOMALY |
| Yellow | Calibration failed (dead channel); restarts automatically |
| Magenta | Model load or inference error |

LED 5 is the low-battery indicator from the upstream firmware.

## Serial output

The console runs at 115200 baud on UART0 and USB-Serial/JTAG. Main line types:
- `EMG_MODEL:` model and arena information at boot, including whether the quantisation matches
  `emg_model_params.h`;
- `SELFTEST:` the 7 self-test windows (device MSE, Python MSE, decision, time);
- `CAPTURE_BEGIN … CAPTURE_END`: 1,240 raw samples at boot, for `tools/compare_capture.py`;
- `STATS:` every 5 s: ADC rate, MAV rate, errors, drops, max frame time, battery;
- `MAV,<index>,<ch1>,<ch2>,<ch3>`: every MAV sample (`EMG_LOG_MAV 1`);
- `CAL:` calibration progress and the resulting means;
- `INF: #n MSE … | threshold 0.546828 | NORMAL/ANOMALY | <µs> | anomalies so far a/b`.
