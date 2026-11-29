# Model details

## Architecture

Layer shapes and parameter counts below were read from `outputs/models/emg_autoencoder.keras`.

| # | Layer | Output shape | Activation | Padding | Parameters |
|---|---|---|---|---|---|
| 0 | Input | 32 × 3 | | | 0 |
| 1 | Conv1D, 8 filters, kernel 5, stride 2 | 16 × 8 | ReLU | same | 128 |
| 2 | Conv1D, 16 filters, kernel 5, stride 2 | 8 × 16 | ReLU | same | 656 |
| 3 | Flatten | 128 | | | 0 |
| 4 | Dense 8 (bottleneck) | 8 | ReLU | | 1,032 |
| 5 | Dense 128 | 128 | ReLU | | 1,152 |
| 6 | Reshape | 8 × 16 | | | 0 |
| 7 | Conv1DTranspose, 8 filters, kernel 5, stride 2 | 16 × 8 | ReLU | same | 648 |
| 8 | Conv1DTranspose, 3 filters, kernel 5, stride 2 | 32 × 3 | linear | same | 123 |
| | **Total** | | | | **3,739** |

- The model needs 16,128 multiply-accumulates per window.
- The 96 input values are compressed into an 8-value bottleneck, so the network must learn the typical
  structure of a healthy activation pattern rather than copy its input.

## Input and output

| | Float model | Deployed INT8 model |
|---|---|---|
| Input | float32 `[batch, 32, 3]` | int8 `[1, 32, 3]`, scale 0.020054603, zero point 4 |
| Output | float32 `[batch, 32, 3]` | int8 `[1, 32, 3]`, scale 0.015232063, zero point 3 |
| Meaning | x = ln(clip(MAV/cal, 0.05, 20)); time oldest → newest; channels R-TA, R-GM, L-TA | same, quantised as q = round(x / scale) + zero point |

## Training

| Setting | Value |
|---|---|
| Loss | Mean squared error (input = target) |
| Optimiser | Adam, initial learning rate 0.003 |
| LR schedule | ReduceLROnPlateau on training loss, factor 0.5, patience 10, min 1e-5 |
| Epochs / batch | 150 / 128, shuffled |
| Seed | 42 (`numpy`, `tf.keras.utils.set_random_seed`) |
| Cross-validation | 5 folds over 48 development participants: one model per fold, for the out-of-fold errors |
| Final model | Trained on all 48 development participants, 131.1 s in Colab; final training MSE 0.1449 |

Training curves are in `outputs/figures/05_training_loss.png`.

## Anomaly decision

```
error  = mean over 32×3 of (x − x̂)²      (x̂ = dequantised INT8 output)
label  = ANOMALY if error > 0.546828 else NORMAL
```

- The threshold is the 99th percentile of the out-of-fold INT8 errors on the 48 development
  participants.
- The float model's threshold (0.547027) is kept for reference only.

## Conversion and quantisation

| Model | File | Size | SHA-256 (first 16) |
|---|---|---|---|
| Keras (float) | `outputs/models/emg_autoencoder.keras` | 94,092 B | `f34606a4cb26ea5d` |
| TFLite float32 | `outputs/models/emg_autoencoder_float32.tflite` | 21,260 B | `f9399ac237a3ba8f` |
| **TFLite INT8 (deployed)** | `outputs/models/emg_autoencoder_int8.tflite` (= `outputs/deployment/…`) | **15,280 B** | `85612b056768dc9b` |

**INT8 conversion settings:**
- `TFLiteConverter.from_keras_model` with `Optimize.DEFAULT`;
- a representative dataset of 1,000 training windows;
- `supported_ops = [TFLITE_BUILTINS_INT8]`;
- `inference_input_type = inference_output_type = tf.int8`.

**Resulting ops:** `CONV_2D`, `FULLY_CONNECTED`, `RESHAPE`, `TRANSPOSE_CONV`.
- Conv1D layers are lowered to 2-D convolutions.
- TFLite-Micro (`esp-tflite-micro` 1.4.3) supports all four ops. The firmware registers exactly these.

**Float vs INT8 on the 3,042 test windows:**
- error correlation 0.99977;
- the same NORMAL/ANOMALY decision on 100.0 % of windows;
- 0.0 % false alarms for both.

See `outputs/figures/11_quantization_error_scatter.png` and
`outputs/quantization_comparison_synthetic.csv`.

## Deployment files

The notebook generates these, and they must always be used **as a set**:

| File | Content | Used by |
|---|---|---|
| `outputs/deployment/emg_model_data.h` | INT8 model as `const unsigned char[]` (15,280 B) | Firmware (`main/include/`, byte-identical) |
| `outputs/deployment/emg_model_params.h` | Filter coefficients, MAV block, calibration, window, quantisation, threshold | Firmware (`main/include/`, byte-identical) |
| `outputs/deployment/emg_test_vector.h` | One real quantised window, expected error 0.134786 | Self-test reference |
| `outputs/deployment/deployment_spec.json` | The same constants in JSON | Documentation and tools |

At start-up the firmware compares the model's quantisation with `emg_model_params.h`. If they differ,
it refuses to run (magenta LEDs). This protects against mixing files from different training runs.

## On-device resources (ESP32-C6, measured 2026-11-27)

| Resource | Value |
|---|---|
| Tensor arena | 3,740 B used of 16,384 B allocated |
| Inference time | 8.16–8.80 ms per window (7 self-test windows + live windows) |
| Firmware image | 759,600 B (72.4 % of the 1 MB factory partition), model included |
