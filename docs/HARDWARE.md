# Hardware and firmware integration

## 1. Board

The values below were read from the board with `esptool` on 2026-11-27.

| Item | Value |
|---|---|
| Board | Upside Down Labs Neuro PlayGround (NPG) Lite Explorer |
| Chip | ESP32-C6FH4 (QFN32), revision v0.1, single RISC-V core at 160 MHz, 40 MHz crystal |
| Flash | 4 MB embedded |
| USB | Built-in USB-Serial/JTAG (VID:PID 303A:1001) |
| EMG front end | 3 on-board BioAmp channels (CH1–CH3) |
| LEDs | 6 NeoPixels on GPIO 15 |
| Power | USB 5 V, or the board's battery (3.92 V measured at boot) |

## 2. Signal connections

| Model channel | Muscle | Board input | ESP32-C6 ADC |
|---|---|---|---|
| CH1 | Right tibialis anterior | BioAmp CH1 | ADC1 channel 0 |
| CH2 | Right gastrocnemius medialis | BioAmp CH2 | ADC1 channel 1 |
| CH3 | Left tibialis anterior | BioAmp CH3 | ADC1 channel 2 |
| (battery) | | internal | ADC1 channel 6 |

**ADC settings** (`main/main.c`):
- continuous (DMA) mode, 12-bit, 12 dB attenuation;
- 4 channels × 500 Hz, frames of 25 samples per channel;
- upstream's `SECONDARY_CH` option (ADC channels 3–5) is left disabled.

The channel → muscle mapping is fixed by the model: the order R-TA, R-GM, L-TA must not change.

## 3. Electrode placement (planned protocol, not yet carried out)

| Channel | Placement |
|---|---|
| CH1 (R-TA) | Two gel electrodes on the outer front of the right shin, about 4 finger-widths below the knee, just outside the shin bone, along the muscle, about 2 cm apart |
| CH2 (R-GM) | Two electrodes on the bulk of the inner (medial) calf, along the muscle, about 2 cm apart |
| CH3 (L-TA) | As CH1, on the left leg |
| REF | One electrode on a bony spot (outer ankle bone or kneecap) |

**Reducing mains interference:**
- run the laptop on battery (charger unplugged) or power the board from its own battery;
- keep the cables short and secured.

## 4. Software environment

| Item | Version |
|---|---|
| ESP-IDF | **v5.3.1** (target `esp32c6`) |
| Toolchain | riscv32-esp-elf-gcc 13.2.0 (esp-13.2.0_20240530), installed with ESP-IDF |
| Components | `espressif/esp-tflite-micro` 1.4.3, `espressif/esp-nn` 1.5.0 (`main/idf_component.yml`, `dependencies.lock`) |
| esptool | 4.14.0 (with ESP-IDF 5.3.1) |
| Host tools | Python 3 with `pyserial` (for `tools/serial_log.py`), `numpy` (for `tools/compare_capture.py`), `tensorflow` (for `tools/gen_reference.py`) |

**Install ESP-IDF v5.3.1** by following Espressif's guide for your OS:
https://docs.espressif.com/projects/esp-idf/en/v5.3.1/esp32c6/get-started/index.html
For example, on macOS or Linux:

```bash
mkdir -p ~/esp && cd ~/esp
git clone -b v5.3.1 --recursive https://github.com/espressif/esp-idf.git esp-idf-v5.3.1
cd esp-idf-v5.3.1 && ./install.sh esp32c6
. ./export.sh
```

## 5. Firmware configuration

| Setting | Value | Where |
|---|---|---|
| Flash size | 4 MB (upstream used 2 MB; changed to match the board) | `sdkconfig` |
| Flash mode / frequency | DIO, 80 MHz | `sdkconfig` |
| Partition table | Single app: nvs 0x9000 (24 KB), phy_init 0xF000 (4 KB), factory 0x10000 (1 MB) | `sdkconfig` (default single-app layout) |
| Console | UART0 + USB-Serial/JTAG secondary, 115200 baud | `sdkconfig` |
| Power management | `esp_pm_configure()` disabled (no light sleep) | `main/main.c` |
| `EMG_LOG_MAV` | 1: print every MAV sample | `main/main.c` |
| `EMG_RAW_CAPTURE_SAMPLES` | 1240: raw samples captured at boot for the C-vs-Python check (0 = off) | `main/main.c` |
| `EMG_SETTLE_MAV_SAMPLES` | 16 (~1 s) | `main/main.c` |
| `EMG_STATUS_PIXELS` | 5 (LEDs 0–4 show the status; LED 5 = low battery) | `main/main.c` |
| Model constants | Filter, calibration, window, quantisation, threshold | `main/include/emg_model_params.h` (generated, do not edit by hand) |

## 6. Build, flash, monitor

```bash
cd firmware/esp-idf
. ~/esp/esp-idf-v5.3.1/export.sh
idf.py build
ls /dev/cu.usbmodem* /dev/ttyACM* 2>/dev/null     # find the port (Windows: Device Manager → COM port)
idf.py -p <PORT> flash monitor                     # Ctrl+] exits the monitor
```

The exact command used on 2026-11-27 (it writes only the bootloader, the partition table and the app):

```bash
python -m esptool --chip esp32c6 -p <PORT> -b 460800 --before default_reset --after hard_reset write_flash \
  --flash_mode dio --flash_size 4MB --flash_freq 80m \
  0x0 build/bootloader/bootloader.bin 0x8000 build/partition_table/partition-table.bin 0x10000 build/NPG-Lite-IDF-Firmware.bin
```

**Logging without resetting the board repeatedly.** `tools/serial_log.py` keeps DTR/RTS in a safe
state, so the board is not held in reset:

```bash
python tools/serial_log.py <PORT> 30 capture.log --reset     # 30 s from a fresh reset
tr -d '\r' < capture.log > capture_clean.log
python tools/compare_capture.py capture_clean.log            # chip vs Python MAV on the boot raw capture + mains share
```

## 7. Hardware test status

| # | Test | Status (2026-11-27) |
|---|---|---|
| 1 | Firmware build (ESP-IDF 5.3.1) | Passed; repeated from this repository on 2026-11-29 |
| 2 | Flash, 3 regions hash-verified | Passed |
| 3 | Clean boot, BLE initialisation and advertising | Passed |
| 4 | INT8 model load and quantisation check | Passed |
| 5 | 7-window on-chip self-test | Passed 7/7 |
| 6 | ADC rate 500 Hz, no dropped samples (20 s) | Passed |
| 7 | Chip vs Python on 1,240 real raw samples (40 MAV blocks) | Passed: max relative difference 8.8e-7 |
| 8 | Calibration and inference loop mechanics | Passed (mechanics only) |
| 9 | Green LED on NORMAL | Seen (without electrodes) |
| 10 | Electrode signal check per channel | **Not done** |
| 11 | Valid calibration while walking | **Not done** |
| 12 | Normal walking test (minutes) | **Not done** |
| 13 | Simulated deviations (foot slap, toe walking, limp), red LED | **Not done** |
| 14 | BLE streaming to the Chords app | **Not done** |
| 15 | Battery-only operation | **Not done** |

## 8. Next steps

To complete the physical validation:
1. **One channel at a time:** relax, contract, relax for 30 s each. The MAV during contraction should
   be clearly higher than at rest (roughly ≥ 2×), and the mains share should drop well below the 94–97 %
   seen without electrodes.
2. **If mains interference still dominates:**
   - check the contact, the REF electrode and the charger;
   - then decide on a 50 Hz notch filter. That is a preprocessing change, so the Python reference and
     the host test must be updated.
3. **Calibrate and walk.** Attach all channels, start walking, then reset. The LEDs are blue for about
   22 s, then green for normal walking. Record several minutes of `INF:` lines.
4. **Simulated deviations,** clearly labelled as such, with ≥ 30 s of each and normal walking in
   between. Do not reset, or the calibration will be redone. Report the outcome honestly, including
   deviations that stay green.
