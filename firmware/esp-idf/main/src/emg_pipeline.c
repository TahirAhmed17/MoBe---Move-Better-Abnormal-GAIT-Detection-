// EMG gait-anomaly pre-processing pipeline (pure C). See emg_pipeline.h.
#include "emg_pipeline.h"

#include <math.h>
#include <string.h>

float emg_biquad_step(emg_biquad_t *s, const emg_biquad_coeffs_t *c, float in) {
  // Same difference equation as raw_to_mav() in the notebook (direct form I).
  float out = c->b0 * in + c->b1 * s->x1 + c->b2 * s->x2 - c->a1 * s->y1 - c->a2 * s->y2;
  s->x2 = s->x1;
  s->x1 = in;
  s->y2 = s->y1;
  s->y1 = out;
  return out;
}

void emg_mav_init(emg_mav_t *m, const emg_biquad_coeffs_t *coeffs, int block) {
  memset(m, 0, sizeof(*m));
  m->coeffs = *coeffs;
  m->block = block;
}

bool emg_mav_push(emg_mav_t *m, const float raw[EMG_PIPE_CHANNELS],
                  float mav_out[EMG_PIPE_CHANNELS]) {
  for (int ch = 0; ch < EMG_PIPE_CHANNELS; ch++) {
    m->acc[ch] += fabsf(emg_biquad_step(&m->hp[ch], &m->coeffs, raw[ch]));
  }
  if (++m->count < m->block) return false;
  for (int ch = 0; ch < EMG_PIPE_CHANNELS; ch++) {
    mav_out[ch] = m->acc[ch] / (float)m->block;
    m->acc[ch] = 0.0f;
  }
  m->count = 0;
  return true;
}

void emg_cal_init(emg_cal_t *c, int settle_needed, int needed, float min_valid_mean) {
  memset(c, 0, sizeof(*c));
  c->settle_needed = settle_needed;
  c->needed = needed;
  c->min_valid_mean = min_valid_mean;
  c->failed_channel = -1;
}

emg_cal_status_t emg_cal_push(emg_cal_t *c, const float mav[EMG_PIPE_CHANNELS]) {
  if (c->done) return EMG_CAL_DONE;
  if (c->settle_count < c->settle_needed) {
    c->settle_count++;
    return EMG_CAL_SETTLING;
  }
  for (int ch = 0; ch < EMG_PIPE_CHANNELS; ch++) c->sum[ch] += mav[ch];
  if (++c->count < c->needed) return EMG_CAL_COLLECTING;

  for (int ch = 0; ch < EMG_PIPE_CHANNELS; ch++) {
    float m = (float)(c->sum[ch] / c->count);
    // !(m > min) also rejects NaN
    if (!(m > c->min_valid_mean) || isinf(m)) {
      c->failed_channel = ch;
      c->count = 0;
      for (int k = 0; k < EMG_PIPE_CHANNELS; k++) c->sum[k] = 0.0;
      return EMG_CAL_FAILED;
    }
    c->mean[ch] = m;
  }
  c->failed_channel = -1;
  c->done = true;
  return EMG_CAL_DONE;
}

void emg_normalise(const float mav[EMG_PIPE_CHANNELS], const float cal_mean[EMG_PIPE_CHANNELS],
                   float ratio_min, float ratio_max, float out[EMG_PIPE_CHANNELS]) {
  for (int ch = 0; ch < EMG_PIPE_CHANNELS; ch++) {
    float r = mav[ch] / cal_mean[ch];
    if (!isfinite(r) || r < ratio_min) r = ratio_min;  // np.clip; NaN guard
    if (r > ratio_max) r = ratio_max;
    out[ch] = logf(r);
  }
}

void emg_window_init(emg_window_t *w, int step) {
  memset(w, 0, sizeof(*w));
  w->step = step;
}

bool emg_window_push(emg_window_t *w, const float x[EMG_PIPE_CHANNELS]) {
  for (int ch = 0; ch < EMG_PIPE_CHANNELS; ch++) w->ring[w->head][ch] = x[ch];
  w->head = (w->head + 1) % EMG_PIPE_WINDOW;
  if (w->filled < EMG_PIPE_WINDOW) {
    w->filled++;
    if (w->filled == EMG_PIPE_WINDOW) {
      w->since = 0;
      return true;  // first complete window
    }
    return false;
  }
  if (++w->since >= w->step) {
    w->since = 0;
    return true;
  }
  return false;
}

void emg_window_copy(const emg_window_t *w, float out[EMG_PIPE_VALUES]) {
  // When full, head points at the oldest sample.
  int start = (w->filled == EMG_PIPE_WINDOW) ? w->head : 0;
  for (int t = 0; t < EMG_PIPE_WINDOW; t++) {
    int idx = (start + t) % EMG_PIPE_WINDOW;
    for (int ch = 0; ch < EMG_PIPE_CHANNELS; ch++) {
      out[t * EMG_PIPE_CHANNELS + ch] = w->ring[idx][ch];
    }
  }
}

void emg_quantize(const float *x, int n, float scale, int zero_point, int8_t *q) {
  for (int i = 0; i < n; i++) {
    long v = lroundf(x[i] / scale) + zero_point;
    if (v < -128) v = -128;
    if (v > 127) v = 127;
    q[i] = (int8_t)v;
  }
}

float emg_mse(const float *x, const int8_t *q_out, int n, float scale, int zero_point) {
  float acc = 0.0f;
  for (int i = 0; i < n; i++) {
    float y = ((float)q_out[i] - (float)zero_point) * scale;
    float d = x[i] - y;
    acc += d * d;
  }
  return acc / (float)n;
}
