// Host-side test: runs main/src/emg_pipeline.c on the golden raw input produced by
// tools/gen_reference.py and compares every stage with the Python reference.
//
// Build & run (from the firmware project folder):
//   cc -std=c11 -O2 -Wall -Wextra -Imain/include tools/host_test/host_test.c main/src/emg_pipeline.c -lm -o /tmp/emg_host_test
//   /tmp/emg_host_test tools/host_test
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "emg_pipeline.h"

#define MAXN 40000
static float raw[MAXN][3];
static float py_mav[MAXN][3];
static float py_norm[MAXN][3];
static int fails = 0;

#define CHECK(cond, ...)                         \
  do {                                           \
    if (cond) {                                  \
      printf("[PASS] ");                         \
    } else {                                     \
      printf("[FAIL] ");                         \
      fails++;                                   \
    }                                            \
    printf(__VA_ARGS__);                         \
    printf("\n");                                \
  } while (0)

static int read_rows(const char *path, float (*dst)[3], int max) {
  FILE *f = fopen(path, "r");
  if (!f) { perror(path); exit(2); }
  int n = 0;
  while (n < max && fscanf(f, "%f %f %f", &dst[n][0], &dst[n][1], &dst[n][2]) == 3) n++;
  fclose(f);
  return n;
}

int main(int argc, char **argv) {
  const char *d = argc > 1 ? argv[1] : "tools/host_test";
  char p[512];
  // parameters (same values as emg_model_params.h / golden_meta.json)
  const emg_biquad_coeffs_t co = {0.837087990f, -1.674175980f, 0.837087990f, -1.647457618f, 0.700894342f};
  const int BLOCK = 31, SETTLE = 16, CAL_N = 323, STEP = 8;
  const float RMIN = 0.05f, RMAX = 20.0f, IN_S = 0.020054603f, OUT_S = 0.015232063f, THR = 0.546828f;
  const int IN_Z = 4, OUT_Z = 3;

  snprintf(p, sizeof p, "%s/golden_raw.txt", d); int n_raw = read_rows(p, raw, MAXN);
  snprintf(p, sizeof p, "%s/golden_mav.txt", d); int n_mav = read_rows(p, py_mav, MAXN);
  snprintf(p, sizeof p, "%s/golden_norm.txt", d); int n_norm = read_rows(p, py_norm, MAXN);
  float py_cal[1][3];
  snprintf(p, sizeof p, "%s/golden_cal.txt", d); read_rows(p, py_cal, 1);
  printf("loaded %d raw, %d MAV, %d normalised samples\n", n_raw, n_mav, n_norm);

  // ---- stage 1: high-pass + rectify + 31-sample MAV ----
  emg_mav_t m; emg_mav_init(&m, &co, BLOCK);
  static float c_mav[MAXN][3]; int nm = 0; double max_rel = 0;
  for (int i = 0; i < n_raw; i++) {
    float out[3];
    if (emg_mav_push(&m, raw[i], out)) {
      for (int ch = 0; ch < 3; ch++) {
        c_mav[nm][ch] = out[ch];
        double rel = fabs(out[ch] - py_mav[nm][ch]) / fmax(1e-6, fabs(py_mav[nm][ch]));
        if (rel > max_rel) max_rel = rel;
      }
      nm++;
    }
  }
  CHECK(nm == n_mav, "MAV count: C %d vs Python %d (block %d -> %.3f MAV/s at 500 Hz)", nm, n_mav, BLOCK, 500.0 / BLOCK);
  CHECK(max_rel < 1e-4, "MAV values: max relative difference C(float32) vs Python(float64) = %.2e", max_rel);

  // ---- stage 2: settle + calibration ----
  emg_cal_t cal; emg_cal_init(&cal, SETTLE, CAL_N, 1e-3f);
  int k = 0; emg_cal_status_t st = EMG_CAL_SETTLING;
  while (k < nm && st != EMG_CAL_DONE) st = emg_cal_push(&cal, c_mav[k++]);
  double cal_rel = 0;
  for (int ch = 0; ch < 3; ch++) cal_rel = fmax(cal_rel, fabs(cal.mean[ch] - py_cal[0][ch]) / py_cal[0][ch]);
  CHECK(st == EMG_CAL_DONE && k == SETTLE + CAL_N, "calibration done after %d MAV samples (settle %d + cal %d)", k, SETTLE, CAL_N);
  CHECK(cal_rel < 1e-4, "calibration means C [%.4f %.4f %.4f] vs Python [%.4f %.4f %.4f] (max rel %.1e)",
        cal.mean[0], cal.mean[1], cal.mean[2], py_cal[0][0], py_cal[0][1], py_cal[0][2], cal_rel);

  // ---- stage 3: normalisation + window + quantisation + MSE ----
  snprintf(p, sizeof p, "%s/golden_windows.txt", d);
  FILE *wf = fopen(p, "r"); if (!wf) { perror(p); return 2; }
  emg_window_t w; emg_window_init(&w, STEP);
  int nn = 0, nw = 0, q_mismatch_vals = 0, q_max_diff = 0, dec_mismatch = 0; double norm_max = 0, mse_max = 0;
  for (; k < nm; k++) {
    float x[3]; emg_normalise(c_mav[k], cal.mean, RMIN, RMAX, x);
    for (int ch = 0; ch < 3; ch++) norm_max = fmax(norm_max, fabs(x[ch] - py_norm[nn][ch]));
    nn++;
    if (!emg_window_push(&w, x)) continue;
    float win[96]; emg_window_copy(&w, win);
    int8_t q[96]; emg_quantize(win, 96, IN_S, IN_Z, q);
    int py_q[96], py_qo[96]; float py_mse; int py_dec;
    for (int i = 0; i < 96; i++) if (fscanf(wf, "%d", &py_q[i]) != 1) { printf("golden read error\n"); return 2; }
    fscanf(wf, " |");
    for (int i = 0; i < 96; i++) if (fscanf(wf, "%d", &py_qo[i]) != 1) { printf("golden read error\n"); return 2; }
    if (fscanf(wf, " | %f %d", &py_mse, &py_dec) != 2) { printf("golden read error\n"); return 2; }
    int8_t qo[96];
    for (int i = 0; i < 96; i++) {
      int dq = abs(q[i] - py_q[i]);
      if (dq) q_mismatch_vals++;
      if (dq > q_max_diff) q_max_diff = dq;
      qo[i] = (int8_t)py_qo[i];   // model output from Python (model itself is tested on the board)
    }
    float c_mse = emg_mse(win, qo, 96, OUT_S, OUT_Z);
    mse_max = fmax(mse_max, fabs(c_mse - py_mse));
    if ((c_mse > THR) != py_dec) dec_mismatch++;
    nw++;
  }
  fclose(wf);
  CHECK(nn == n_norm, "normalised samples: C %d vs Python %d", nn, n_norm);
  CHECK(norm_max < 1e-4, "normalisation ln(clip(MAV/cal)): max abs difference %.2e", norm_max);
  CHECK(nw == 75, "windows emitted: %d (first after 32 samples, then every %d)", nw, STEP);
  CHECK(q_max_diff <= 1 && q_mismatch_vals <= nw * 96 / 1000,
        "int8 input quantisation: %d of %d values differ, max %d LSB (float32 vs float64 rounding)", q_mismatch_vals, nw * 96, q_max_diff);
  CHECK(mse_max < 1e-5, "reconstruction MSE (same model output): max abs difference %.2e", mse_max);
  CHECK(dec_mismatch == 0, "NORMAL/ANOMALY decisions identical to Python: %d mismatches", dec_mismatch);

  // ---- stage 4: window ordering / stride with known values ----
  emg_window_t t; emg_window_init(&t, STEP);
  int emitted_at[16], ne = 0; float buf[96]; int order_ok = 1;
  for (int s = 0; s < 70; s++) {
    float v[3] = {(float)s, 1000.0f + s, 2000.0f + s};
    if (emg_window_push(&t, v)) {
      emitted_at[ne++] = s;
      emg_window_copy(&t, buf);
      for (int i = 0; i < 32; i++) {   // must be samples s-31 .. s, channel order preserved
        int exp_s = s - 31 + i;
        if (buf[i * 3] != exp_s || buf[i * 3 + 1] != 1000 + exp_s || buf[i * 3 + 2] != 2000 + exp_s) order_ok = 0;
      }
    }
  }
  CHECK(ne == 5 && emitted_at[0] == 31 && emitted_at[1] == 39 && emitted_at[4] == 63,
        "window emitted after samples %d,%d,%d,%d,%d (expected 31,39,47,55,63)", emitted_at[0], emitted_at[1], emitted_at[2], emitted_at[3], emitted_at[4]);
  CHECK(order_ok, "every window holds the last 32 samples, oldest first, channels R-TA/R-GM/L-TA in place");

  // ---- stage 5: calibration rejection + normalisation edge cases ----
  emg_cal_t bad; emg_cal_init(&bad, 2, 5, 1e-3f); float zero_ch[3] = {10, 0, 10}; emg_cal_status_t bs = 0;
  for (int i = 0; i < 7; i++) bs = emg_cal_push(&bad, zero_ch);
  CHECK(bs == EMG_CAL_FAILED && bad.failed_channel == 1 && !bad.done, "calibration rejects a dead channel (mean 0 on CH2) and restarts");
  float nan_mav[3] = {NAN, 1e9f, 0.0f}, cm[3] = {1, 1, 1}, xo[3];
  emg_normalise(nan_mav, cm, RMIN, RMAX, xo);
  CHECK(fabsf(xo[0] - logf(RMIN)) < 1e-6 && fabsf(xo[1] - logf(RMAX)) < 1e-6 && fabsf(xo[2] - logf(RMIN)) < 1e-6,
        "normalisation clips NaN/huge/zero to [ln 0.05, ln 20] = [%.4f, %.4f]", logf(RMIN), logf(RMAX));
  int8_t qq[3]; float big[3] = {100.0f, -100.0f, 0.0f}; emg_quantize(big, 3, IN_S, IN_Z, qq);
  CHECK(qq[0] == 127 && qq[1] == -128 && qq[2] == IN_Z, "quantisation saturates to [-128,127]; x=0 -> zero point %d", IN_Z);

  printf("\nHOST TEST SUMMARY: %s (%d failure%s)\n", fails ? "FAILED" : "ALL PASSED", fails, fails == 1 ? "" : "s");
  return fails ? 1 : 0;
}
