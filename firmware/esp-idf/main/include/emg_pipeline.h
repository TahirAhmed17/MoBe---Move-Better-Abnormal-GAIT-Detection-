// EMG gait-anomaly pre-processing pipeline (pure C, no ESP-IDF dependencies).
//
// The same file is compiled into the ESP32-C6 firmware and into the host-side
// tests (tools/host_test), so the board and the Python reference can be compared
// on identical inputs.
//
// Pipeline (matches the Colab notebook, section 7 and 16):
//   raw ADC @ 500 Hz -> 2nd-order 20 Hz high-pass -> |x| -> mean of 31 samples (MAV)
//   -> settle (discard) -> 20 s calibration mean per channel
//   -> x = ln(clip(MAV / cal_mean, 0.05, 20)) -> 32 x 3 window, new window every 8 MAV samples
//   -> int8 quantisation -> autoencoder -> MSE(x_float, dequantised output) > threshold ?
#ifndef EMG_PIPELINE_H
#define EMG_PIPELINE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EMG_PIPE_CHANNELS 3   // R-TA, R-GM, L-TA (model channel order)
#define EMG_PIPE_WINDOW 32    // MAV samples per model window
#define EMG_PIPE_VALUES (EMG_PIPE_WINDOW * EMG_PIPE_CHANNELS)

// ---------------- high-pass biquad (direct form I) ----------------
typedef struct {
  float x1, x2, y1, y2;
} emg_biquad_t;

typedef struct {
  float b0, b1, b2, a1, a2;  // a0 normalised to 1
} emg_biquad_coeffs_t;

float emg_biquad_step(emg_biquad_t *s, const emg_biquad_coeffs_t *c, float in);

// ---------------- MAV (filter + rectify + block mean) ----------------
typedef struct {
  emg_biquad_t hp[EMG_PIPE_CHANNELS];
  emg_biquad_coeffs_t coeffs;
  float acc[EMG_PIPE_CHANNELS];
  int count;
  int block;  // raw samples per MAV value (31)
} emg_mav_t;

void emg_mav_init(emg_mav_t *m, const emg_biquad_coeffs_t *coeffs, int block);
// Push one time sample (one raw value per channel). Returns true and fills
// mav_out when a block of `block` samples is complete.
bool emg_mav_push(emg_mav_t *m, const float raw[EMG_PIPE_CHANNELS],
                  float mav_out[EMG_PIPE_CHANNELS]);

// ---------------- calibration ----------------
typedef enum {
  EMG_CAL_SETTLING = 0,    // discarding start-up samples (filter transient)
  EMG_CAL_COLLECTING = 1,  // accumulating the calibration walk
  EMG_CAL_DONE = 2,        // means are valid
  EMG_CAL_FAILED = 3,      // a mean was invalid; state was reset to COLLECTING
} emg_cal_status_t;

typedef struct {
  int settle_needed, settle_count;
  int needed, count;
  double sum[EMG_PIPE_CHANNELS];
  float mean[EMG_PIPE_CHANNELS];
  float min_valid_mean;
  int failed_channel;  // 0-based channel of the last failure, -1 if none
  bool done;
} emg_cal_t;

void emg_cal_init(emg_cal_t *c, int settle_needed, int needed, float min_valid_mean);
emg_cal_status_t emg_cal_push(emg_cal_t *c, const float mav[EMG_PIPE_CHANNELS]);

// ---------------- normalisation ----------------
// x = ln(clip(mav / cal_mean, ratio_min, ratio_max)); non-finite ratios -> ratio_min
void emg_normalise(const float mav[EMG_PIPE_CHANNELS], const float cal_mean[EMG_PIPE_CHANNELS],
                   float ratio_min, float ratio_max, float out[EMG_PIPE_CHANNELS]);

// ---------------- rolling window ----------------
typedef struct {
  float ring[EMG_PIPE_WINDOW][EMG_PIPE_CHANNELS];
  int head;    // index where the next sample is written
  int filled;  // number of valid samples (<= EMG_PIPE_WINDOW)
  int since;   // new samples since the last window was emitted
  int step;    // emit a window every `step` new samples once full (8)
} emg_window_t;

void emg_window_init(emg_window_t *w, int step);
// Returns true when a new window is due (first time when full, then every `step`).
bool emg_window_push(emg_window_t *w, const float x[EMG_PIPE_CHANNELS]);
// Copies the window oldest -> newest, interleaved [t][ch] = model layout [1,32,3].
void emg_window_copy(const emg_window_t *w, float out[EMG_PIPE_VALUES]);

// ---------------- quantisation / error ----------------
void emg_quantize(const float *x, int n, float scale, int zero_point, int8_t *q);
// Mean over n of (x[i] - (q_out[i] - zero_point) * scale)^2, x = float model input.
float emg_mse(const float *x, const int8_t *q_out, int n, float scale, int zero_point);

#ifdef __cplusplus
}
#endif
#endif  // EMG_PIPELINE_H
