# Troubleshooting

## Python and the notebook

| Symptom | Cause / fix |
|---|---|
| `ImportError: No TFLite interpreter found` | TensorFlow ≥ 2.20 is phasing out `tf.lite.Interpreter`. `pip install ai-edge-litert`. In Colab, the notebook installs it automatically when needed |
| Deprecation warning about `tf.lite.Interpreter` | Harmless. The notebook prefers `ai_edge_litert` if it is installed |
| macOS: kernel dies or hangs when pandas and TensorFlow are imported together | A pyarrow/TensorFlow conflict on some macOS Python builds. The first cell sets `sys.modules['pyarrow'] = None` on macOS; keep it, and import pandas after it |
| `AssertionError: unexpected number of EMG files` | The download was incomplete or PhysioNet changed its listing. Delete `data/EMG_Data/` and re-run §3. Check that https://physionet.org/files/multimodal-gait-dataset/1.0.0/Dataset/EMG_Data/ is reachable |
| `download failed:` after 5 retries | Network or proxy problem. You can download the folder manually into `data/EMG_Data/`, with `README.txt` there and `subject-info.csv` in `data/` |
| Notebook run locally writes to the wrong folder | Start Jupyter from the repository root. The notebook uses `os.path.abspath('.')` as its project folder |
| Results differ slightly from the committed ones after a local re-run | Expected: floating-point results differ between CPUs and library versions (for example an INT8 output zero point of 2 instead of 3, or the threshold in the 4th decimal). `git checkout -- outputs/` restores the reference run |
| Last cell fails outside Colab or asks for Google Drive | The Drive copy only runs in Colab. Decline the prompt or skip the cell; the outputs are already in `outputs/` |
| `scripts/build_notebook.py` removed all outputs from the notebook | By design: it regenerates an *unexecuted* notebook and overwrites `EMG_Gait_Anomaly_TinyML.ipynb`. Restore the executed notebook with `git checkout -- EMG_Gait_Anomaly_TinyML.ipynb` |
| Don't name a script `profile.py` | It shadows Python's `profile` module, which TensorFlow imports |

## Model loading

| Symptom | Cause / fix |
|---|---|
| `ValueError` when loading `.keras` | Needs Keras 3 (TensorFlow ≥ 2.16). Use `tf.keras.models.load_model(path, compile=False)` |
| INT8 model gives large errors on your own data | The input must be normalised exactly as in training (ln(clip(MAV/cal, 0.05, 20)), channel order R-TA, R-GM, L-TA, oldest first) and then quantised with the input scale and zero point |

## Firmware build

| Symptom | Cause / fix |
|---|---|
| `idf.py: command not found` | Run `. ~/esp/esp-idf-v5.3.1/export.sh` in the same terminal |
| Component manager fails to download `esp-tflite-micro` (SSL error) | On macOS with python.org Python: `export SSL_CERT_FILE=/etc/ssl/cert.pem` before `export.sh`. Otherwise check the internet connection or proxy |
| `emg_model_data.h: No such file` | The headers must be in `main/include/`. Copy them from `outputs/deployment/` |
| Build with a different ESP-IDF version | Only v5.3.1 was tested. Other 5.x versions may need `sdkconfig` changes |
| Warnings in `neopixel.c` (`-Wtype-limits`) or esp-tflite-micro (`-Wshadow`) | Known and harmless (upstream code and the third-party component) |
| App too large for its partition | The app is 759,600 B of the 1 MB factory partition. Disable `EMG_RAW_CAPTURE_SAMPLES`/logging if you add features |

## Board and serial

| Symptom | Cause / fix |
|---|---|
| No port appears | Use a data-capable USB cable; check `ls /dev/cu.usbmodem*` (macOS), `/dev/ttyACM*` (Linux), Device Manager (Windows) |
| Board stops responding, or is held in reset, while a serial program is open | Some terminal programs toggle DTR/RTS. Use `tools/serial_log.py`, or unplug and replug |
| LEDs stay blue | Still calibrating (about 22 s after reset), or no MAV data. Check for `STATS:` lines |
| LEDs yellow | Calibration rejected (a channel mean ≤ 0.001 or not finite): an electrode or cable is disconnected. It restarts automatically |
| LEDs magenta | Model load or inference error, for example the quantisation in the model does not match `emg_model_params.h`. Rebuild with the matching pair of headers |
| Always green, even when walking abnormally | The calibration may have been done without proper signal, or the deviation is below the 99th-percentile threshold. Look at the `INF:` MSE values and the `CAL:` means |
| Mostly 50 Hz in the signal | Mains interference: unplug the charger, check the REF electrode and skin contact (see HARDWARE.md §8) |
| `phy_init: saving new calibration data because of checksum failure` at first boot | Harmless one-time radio calibration |

## Restoring the board's previous firmware

Flashing overwrites the board. Before flashing a board you care about, back it up:

```bash
python -m esptool --chip esp32c6 -p <PORT> read_flash 0 0x400000 backup_4MB.bin
# restore later:
python -m esptool --chip esp32c6 -p <PORT> write_flash 0x0 backup_4MB.bin
```
