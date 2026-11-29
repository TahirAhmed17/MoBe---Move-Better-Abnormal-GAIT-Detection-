// INT8 autoencoder inference on the ESP32-C6 (TensorFlow Lite Micro).
#ifndef EMG_MODEL_H
#define EMG_MODEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  size_t model_bytes;
  size_t arena_size;
  size_t arena_used;
  int in_dims[4], out_dims[4];
  int in_ndims, out_ndims;
  float in_scale, out_scale;
  int in_zero_point, out_zero_point;
  bool in_int8, out_int8;
  bool quant_matches_header;  // model tensors == emg_model_params.h
} emg_model_info_t;

// Loads the model, allocates tensors and checks the tensor types, shapes and
// quantisation against emg_model_params.h. Returns false (and logs why) on any mismatch.
bool emg_model_init(emg_model_info_t *info);

// x: 96 float values = window [32][3] (R-TA, R-GM, L-TA), already normalised.
// Quantises x, runs the model, returns MSE(x, dequantised output) in *mse.
bool emg_model_run(const float *x, float *mse, uint32_t *elapsed_us);

#ifdef __cplusplus
}
#endif
#endif  // EMG_MODEL_H
