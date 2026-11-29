# Project overview

## What MoBe is

**MoBe – Move Better: Abnormal Gait Detection** is a TinyML course project (CDS 303 – TinyML). It
detects deviations from a person's normal walking pattern directly on a microcontroller, using surface
EMG from three leg muscles:

| Channel | Muscle | What it shows during walking |
|---|---|---|
| CH1 | Right tibialis anterior (R-TA) | Lifting the foot in swing; heel-strike control |
| CH2 | Right gastrocnemius medialis (R-GM) | Calf push-off at the end of stance |
| CH3 | Left tibialis anterior (L-TA) | The same as CH1 on the other leg, for left/right comparison |

## Why anomaly detection

- **Few abnormal examples.** Labelled abnormal-gait EMG is rare and very varied. A classifier trained
  on a few kinds of abnormal gait would miss the others.
- **What the autoencoder learns.** It learns only what healthy walking looks like, then measures how
  badly each new 2-second window is reconstructed.
- **The decision.** A window is flagged if its reconstruction error exceeds the 99th percentile of the
  errors seen on unseen healthy participants.

## Scope (what was done)

| Stage | Done | Where |
|---|---|---|
| Dataset exploration, channel selection, quality screen | Yes | Notebook §3–§7 |
| Device-compatible features: MAV from raw EMG, calibration normalisation | Yes | Notebook §7.3–§7.4, firmware |
| Participant-level 5-fold CV, held-out test participants | Yes | Notebook §9–§12 |
| Architecture selection on validation data | Yes | Notebook §11, `outputs/architecture_experiment.csv` |
| Synthetic anomaly experiments | Yes (synthetic only) | Notebook §13 |
| TFLite float32 and full-INT8 conversion | Yes | Notebook §14–§16 |
| ESP-IDF firmware with on-device pipeline and inference | Yes | `firmware/esp-idf/` |
| Firmware host test (C vs Python) | Yes, passes | `firmware/esp-idf/tools/host_test/` |
| Flashing and on-chip self-test (no electrodes) | Yes, 2026-11-27 | `results/hardware/` |
| Electrode, walking, real abnormal gait validation | **No** | Planned; see HARDWARE.md §6 |

## What it is not

- **Not a diagnostic or medical device.**
- **Not validated on real abnormal gait.** The "anomalies" in the results are artificial changes to
  healthy recordings.
- **Not yet shown to work end to end on a walking person.** The hardware tests so far were done without
  electrodes.

## Origin of the plan

The project proposal ([academic/project_proposal.pdf](academic/project_proposal.pdf)) set the plan:
- the hardware: NPG Lite, three EMG channels;
- the dataset: PhysioNet multimodal gait dataset;
- the autoencoder approach;
- the INT8 TFLite-Micro deployment.

It also listed open questions. Their answers:

| Proposal question | Answer found |
|---|---|
| Raw or processed EMG in the dataset? | Processed: MAV at 16.05 Hz |
| What does the device stream? | Raw 12-bit ADC at 500 Hz, so the firmware computes MAV itself |
| Do the dataset channels match the electrodes? | Yes: dataset columns 1, 7, 2 |
| Does the model fit in RAM and flash? | Yes: 15 kB model, 3.7 kB tensor arena |
| Can abnormal-gait recordings be obtained? | No, so validation is synthetic |

The course report ([academic/project_report.pdf](academic/project_report.pdf), 2026-11-26) was written
before the hardware work. That is why it lists latency as "not measured on ESP32".
