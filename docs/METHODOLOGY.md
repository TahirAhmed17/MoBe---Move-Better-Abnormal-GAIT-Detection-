# Methodology

This document explains **why** each processing decision was made. The numbers themselves are in
[RESULTS.md](RESULTS.md); the network is in [MODEL_DETAILS.md](MODEL_DETAILS.md). Section numbers
(§) refer to `EMG_Gait_Anomaly_TinyML.ipynb`.

## Ground rules

These are followed throughout the notebook:
1. **No decisions on test data.** Every decision (normalisation, architecture, window length,
   threshold) is made on development or validation participants only. The 9 test participants are
   used once, at the end.
2. **Synthetic anomalies are labelled.** Anomaly experiments use artificial perturbations and are
   always labelled **SYNTHETIC**. They are not evidence about real pathological gait.
3. **No invented numbers.** Every reported number is written to `outputs/results.json` by the code
   that computes it.

## 1. Feature: MAV (§7.4)

- **The dataset provides only MAV**, at 16.05 Hz. Raw EMG is not available.
- **The device has raw EMG**, so the firmware reproduces an MAV-like feature from it:
  1. a 2nd-order 20 Hz high-pass (removes offset and motion artefacts);
  2. the absolute value;
  3. the mean of 31 samples at 500 Hz, giving 16.13 Hz, within 0.5 % of the dataset rate.
- **Absolute amplitudes are not comparable.** Different amplifiers, electrodes and skin contact change
  them. The normalisation below therefore uses ratios, not absolute values.
- **Demonstration:** figure `04_device_raw_to_mav_synthetic_demo.png` shows this computation on a
  synthetic raw signal.

## 2. Normalisation: per-recording calibration (§7.3)

`x = ln(clip(MAV / mean(MAV over the first 20 s), 0.05, 20))`, per channel and per recording.

- **Why ratios.** The device can only know its wearer's level after a short calibration walk. Dividing
  by that mean removes the amplifier, electrode and skin scale, which differs between people and
  sessions.
- **Why the log.**
  - MAV ratios are right-skewed: bursts are several times the mean.
  - The log makes the distribution closer to symmetric and turns "×2" and "×0.5" into equal-sized
    changes.
  - The validation experiment preferred the log ratio over the plain ratio: mean synthetic AUC 0.74
    vs 0.68, and validation MSE relative to the data variance was also better.
- **Why the clip to [0.05, 20].** It bounds the input range for INT8 quantisation and protects against
  dead channels and spikes.
- **What it costs.** The calibration samples are inside each recording, so the first 20 s are used
  both for calibration and for training windows. On the device, the first 20 s must be normal walking.

## 3. Windowing (§8)

- **Length.** 32 samples ≈ 2 s, which covers about 1.3–1.8 strides: the median stride period is
  1.12–1.5 s depending on speed.
- **Step and overlap.** Step 8 (75 % overlap) gives a new decision every ≈ 0.5 s on the device.
- **Total.** 19,461 windows.
- **The 64-sample alternative was rejected** on validation data: mean AUC 0.76 vs 0.80 for the chosen
  configuration, and it needed 7× more parameters.

## 4. Split and cross-validation (§9)

- **Split by participant, not by window.** Windows from the same person are strongly correlated, so a
  window-level split would leak and overstate generalisation.
- **Test:** 9 participants.
- **Development:** 48 participants in 5 folds. Each fold trains on about 38 participants and evaluates
  on about 10 unseen ones.
- **Final model:** trained on all 48 development participants.

## 5. Model selection (§11)

Six configurations were compared, all trained on folds 1–4 and evaluated on the fold-0 validation
participants (`outputs/architecture_experiment.csv`):
- ratio vs log normalisation;
- dense autoencoders of several sizes;
- a Conv1D autoencoder;
- a 64-sample window.

**Selection criterion:** the mean ROC AUC over 11 synthetic perturbation types, applied to validation
windows. This is a validation-only proxy, because no real anomalies exist.

**Result:** the Conv1D autoencoder (3,739 parameters) had the best mean AUC (0.801) and the best
worst-case AUC (0.396), with the fewest parameters.

## 6. Threshold (§12)

- **The out-of-fold error.** Each development window is reconstructed by the cross-validation model
  that did **not** see that participant. These "out-of-fold" errors are what an unseen healthy person
  would produce.
- **The rule.** threshold = 99th percentile of the out-of-fold errors. This was fixed before the test
  set was evaluated.
- **The INT8 threshold.** It is computed the same way from the INT8 versions of the fold models:
  0.546828, vs 0.547027 for the float model. The device uses the INT8 value.
- **The score.** The MSE over all 96 values of a window, between the (dequantised) input and the
  dequantised reconstruction.

## 7. Synthetic anomaly experiments (§13)

**How the perturbations are applied:**
- they are applied to the **MAV signal** of each test recording **after** the first 20 s;
- the calibration mean is computed from the unperturbed first 20 s, so the calibration stays normal,
  as it would on a device;
- the perturbed signal is then normalised and windowed;
- only windows that lie completely after the calibration period are scored, for both the clean and
  the perturbed signals.

**The 11 perturbations:**
- amplitude × 1.5, × 2 and × 0.67 (all channels);
- R-TA × 0.5 and × 0.25 (a crude stand-in for weak toe lift);
- multiplicative log-normal noise, σ 0.3 and 0.6;
- R-GM shifted by 5 and 10 samples (≈ 0.3 s and 0.6 s, a timing change);
- R-TA smoothed with a 32-sample moving average (bursts removed);
- left/right imbalance (R-TA × 1.5, L-TA × 0.6).

**Metrics:**
- the percentage of windows flagged at the fixed threshold;
- the ROC AUC of perturbed vs clean windows (threshold-independent).

`outputs/operating_points_test.csv` repeats the evaluation at the 95th and 97.5th percentile
thresholds, to show the false-alarm vs sensitivity trade-off.

**These perturbations are simple and artificial.** Real pathologies, such as foot drop, spasticity,
Parkinsonian gait or antalgic gait, change many aspects together and may not look like any of them.

## 8. Quantisation (§15)

- **Method.** Full-integer post-training quantisation: int8 weights, activations, input and output.
- **Representative data.** 1,000 random training windows.
- **Validation.** The INT8 model is checked against the float model on all test windows (error
  correlation, decision agreement) and on every synthetic perturbation.

## 9. Device-specific choices (firmware)

These are not part of training, and are documented here so that nothing is hidden:

| Choice | Value | Reason |
|---|---|---|
| Settle period | 16 MAV samples (~1 s) discarded at start-up | Starting transient of the high-pass filter |
| Calibration length | 323 samples at 16.129 Hz = 20.0 s (notebook: 321 at 16.05 Hz) | Same duration |
| Dead-channel rule | Calibration mean ≤ 0.001 ADC counts or not finite → restart | Avoids division by zero |
| Error | MSE between the float input x and the dequantised output | Same definition as the threshold |

**Not done (yet):**
- **No 50 Hz notch filter.** Mains interference dominated the electrode-free signal, but adding a
  notch filter would change the preprocessing compared with training, so it requires a deliberate
  decision and re-validation.
