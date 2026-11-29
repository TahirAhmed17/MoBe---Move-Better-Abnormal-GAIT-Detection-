# EMG TinyML firmware: change log

Working copy: `~/Desktop/NPG-Lite-EMG-Firmware-work/NPG-Lite-IDF-Firmware`
The original archive `~/Downloads/NPG-Lite-IDF-Firmware.rar` is untouched.

**Snapshots and backups**
- `../friend_original_snapshot/` — the friend's sources, unchanged.
- `../friend_windows_build_logs/` — the friend's Windows `build/` folder (build logs and binaries).
- `../board_flash_backup/npg_lite_flash_before_emg_firmware_4MB.bin` — a full 4 MB read of the board
  before any flashing.
  - SHA-256: `d7f542c49261ef87a927e17fffdd98d38617af1ae3fe9de965218f6f7d8c7152`.
  - Verified: the app and bootloader in it are byte-identical to the friend's last Windows build.

## Model artifacts used: Colab run 2026-11-25 only

| File | Source | SHA-256 (first 16) |
|---|---|---|
| `main/include/emg_model_data.h` | Colab `outputs/deployment/` | `a91214da0c9422f2` |
| `main/include/emg_model_params.h` | Colab `outputs/deployment/` | `cc53edd1d41a35f6` |
| INT8 model inside the firmware image | identical to Colab `emg_autoencoder_int8.tflite` | `85612b056768dc9b` |

**Model values**
- Input scale / zero point: 0.020054603 / 4.
- Output scale / zero point: 0.015232063 / 3.
- Threshold: **0.546828** (INT8).

**Why not the handoff's 0.504353:**
- The value appears in none of the transferred files, model artifacts or notebooks.
- The archive contains no model at all.

## Files changed

| File | Change |
|---|---|
| `main/main.c` | Exact filter coefficients (were 4-digit approximations); channel-ID check on every ADC sample; drain all ready ADC frames; pool-overflow counter; per-sample RAW/ADC/battery logs replaced by a 5 s statistics line (the per-sample log was starving the CPU: task watchdog in the friend's log); MAV sent through a queue to a new inference task; calibration / normalisation / window / INT8 inference / classification; LED status (blue start-up/calibration, green NORMAL, red ANOMALY, yellow calibration failure, magenta model error); LED mutex; boot self-test with 7 test windows; boot raw capture for the C-vs-Python check; original BLE streaming to the Chords app restored when the app sends START. Kept: BLE init, battery path, `esp_pm_configure` stays disabled, ADC configuration, debug pins. |
| `main/CMakeLists.txt` | Adds `src/emg_pipeline.c`, `src/emg_model.cc`, `esp_timer`. |
| `main/idf_component.yml` (new) | `espressif/esp-tflite-micro` 1.4.3 (pulls `esp-nn` 1.5.0). |
| `main/include/emg_pipeline.h`, `main/src/emg_pipeline.c` (new) | Pure-C pipeline: filter, MAV, calibration, normalisation, window, quantisation, MSE. The same code is compiled in the host test. |
| `main/include/emg_model.h`, `main/src/emg_model.cc` (new) | TFLite-Micro wrapper. It checks tensor types and shapes, and checks that the model's scales and zero points equal `emg_model_params.h`; it refuses to run otherwise. |
| `main/include/emg_test_windows.h` (generated) | Real and synthetic test windows with expected MSE (Python, reference kernels). |
| `tools/` (new) | `gen_reference.py`, `host_test/`, `compare_capture.py`, `serial_log.py`, plus copies of the Colab deployment files. |
| `main/src/led_strip_encoder.c` | Unchanged from the friend's version (his ESP-IDF 5.3.1 fix is kept). |
| `sdkconfig` | **Only change:** flash size `2MB` → `4MB` (2026-11-27), to match the board's 4 MB flash. ESP-IDF automatically switched the MMU page size from 32 KB to 64 KB. Everything else is the friend's configuration. The previous file is saved as `../sdkconfig.before_flashsize_change`. |

## Configuration decisions

**Calibration sample count**
- The firmware uses **323 MAV samples**, i.e. 20.0 s at the device's 500/31 = 16.129 MAV/s
  (`EMG_CAL_SAMPLES` in the Colab header).
- The notebook's 321 samples correspond to 20 s at the dataset's 16.05 Hz. Both mean "20 seconds".
- The 0.5 % rate difference shortens a 32-sample window from 1.994 s to 1.984 s, which is negligible.

**Settling period (device only)**
- The device ignores 16 MAV samples (~1 s) before calibration, because the filter starts from zero.

**Error definition**
- The firmware uses MSE between the float input x and the dequantised output, which is how the
  threshold was computed.
