"""Python reference for the on-device EMG pipeline + test-vector generator.

Usage (from the firmware project folder):
    python3 tools/gen_reference.py <path to Colab outputs/ folder>

Uses ONLY the Colab artifacts (INT8 model + preprocessed test windows) and the notebook's
formulas. Writes:
  tools/host_test/golden_*.txt     inputs + expected intermediate values for the host C test
  main/include/emg_test_windows.h  real/synthetic windows + expected MSE for the on-board self-test

The model is run with TFLite *reference* kernels (BUILTIN_REF), i.e. plain integer maths
like TFLite-Micro's reference kernels on the ESP32-C6.
"""
import sys, os, re, json
sys.modules['pyarrow'] = None           # macOS TF/pyarrow workaround (see notebook)
import numpy as np
import tensorflow as tf

OUT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
params = open(f'{OUT}/deployment/emg_model_params.h').read()
P = lambda k: float(re.search(rf'#define {k}\s+(\S+)', params).group(1).rstrip('f'))
B = [float(v.rstrip('f')) for v in re.search(r'EMG_HP_B\[3\] = \{([^}]*)\}', params).group(1).split(',')]
A = [float(v.rstrip('f')) for v in re.search(r'EMG_HP_A\[3\] = \{([^}]*)\}', params).group(1).split(',')]
FS, BLOCK = P('EMG_DEVICE_FS_HZ'), int(P('EMG_MAV_BLOCK'))
CAL_N, RMIN, RMAX = int(P('EMG_CAL_SAMPLES')), P('EMG_RATIO_MIN'), P('EMG_RATIO_MAX')
WIN, STEP = int(P('EMG_WINDOW')), int(P('EMG_STEP'))
THR = P('EMG_THRESHOLD')
SETTLE = 16                              # device-only: ~1 s discarded while the high-pass settles

# ---------------- model (reference kernels) ----------------
blob = open(f'{OUT}/models/emg_autoencoder_int8.tflite', 'rb').read()
it = tf.lite.Interpreter(model_content=blob,
                         experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
it.allocate_tensors()
inp, out = it.get_input_details()[0], it.get_output_details()[0]
(SI, ZI), (SO, ZO) = inp['quantization'], out['quantization']
assert abs(SI - P('EMG_IN_SCALE')) < 1e-9 and ZI == int(P('EMG_IN_ZERO_POINT')), 'header/model input quant mismatch'
assert abs(SO - P('EMG_OUT_SCALE')) < 1e-9 and ZO == int(P('EMG_OUT_ZERO_POINT')), 'header/model output quant mismatch'

def quantize(x):                         # notebook TFLiteRunner: np.round(x / s + z), clipped
    return np.clip(np.round(x / SI + ZI), -128, 127).astype(np.int8)

def run_q(q):
    it.set_tensor(inp['index'], q.reshape(1, WIN, 3)); it.invoke()
    return it.get_tensor(out['index']).reshape(-1)

def mse(x, qo):                           # threshold was computed with the FLOAT input x
    return float(np.mean((x.reshape(-1) - (qo.astype(np.float32) - ZO) * SO) ** 2))

# ---------------- notebook pre-processing ----------------
def raw_to_mav(raw):                     # notebook raw_to_mav (float64, direct form I)
    y = np.zeros_like(raw, dtype=np.float64); x1 = x2 = y1 = y2 = np.zeros(raw.shape[1])
    for n in range(len(raw)):
        x0 = raw[n].astype(np.float64)
        y0 = B[0] * x0 + B[1] * x1 + B[2] * x2 - A[1] * y1 - A[2] * y2
        x2, x1, y2, y1 = x1, x0, y1, y0
        y[n] = y0
    nb = len(y) // BLOCK
    return np.abs(y[:nb * BLOCK]).reshape(nb, BLOCK, -1).mean(axis=1)

def normalise(mav, cal):                 # notebook normalise(log=True)
    return np.log(np.clip(mav / cal, RMIN, RMAX)).astype(np.float32)

# ---------------- 1) golden raw-signal test for the host C test ----------------
rng = np.random.default_rng(7)
n = int(60 * FS)                         # 60 s of synthetic raw ADC (NOT real EMG)
t = np.arange(n) / FS
stride = 1.1
env = np.stack([1 + 6 * np.exp(-((t % stride - c) ** 2) / 0.004) for c in (0.10, 0.55, 0.65)], 1)
raw = 1280 + 12 * env * rng.standard_normal(env.shape) + 16 * np.sin(2 * np.pi * 50 * t)[:, None] \
      + 40 * np.sin(2 * np.pi * 0.3 * t)[:, None]          # DC + EMG-like bursts + 50 Hz hum + drift
raw[t > 45, 0] *= 1.0                                        # (kept simple)
raw = np.clip(np.round(raw), 0, 4095)
raw[int(40 * FS):, 1] = np.clip(np.round(1280 + (raw[int(40 * FS):, 1] - 1280) * 2.5), 0, 4095)  # stronger R-GM later
mav = raw_to_mav(raw)
cal = mav[SETTLE:SETTLE + CAL_N].mean(axis=0)
xs = normalise(mav[SETTLE + CAL_N:], cal)
wins = [xs[s:s + WIN] for s in range(0, len(xs) - WIN + 1, STEP)]
gold = []
for w in wins:
    q = quantize(w); qo = run_q(q); e = mse(w, qo)
    gold.append((q, qo, e, int(e > THR)))

hd = f'{HERE}/host_test'; os.makedirs(hd, exist_ok=True)
np.savetxt(f'{hd}/golden_raw.txt', raw, fmt='%d')
np.savetxt(f'{hd}/golden_mav.txt', mav, fmt='%.6f')
np.savetxt(f'{hd}/golden_cal.txt', cal[None], fmt='%.6f')
np.savetxt(f'{hd}/golden_norm.txt', xs, fmt='%.7f')
with open(f'{hd}/golden_windows.txt', 'w') as f:
    for q, qo, e, d in gold:
        f.write(' '.join(map(str, q.reshape(-1))) + ' | ' + ' '.join(map(str, qo.reshape(-1))) + f' | {e:.7f} {d}\n')
json.dump(dict(settle=SETTLE, cal_samples=CAL_N, block=BLOCK, window=WIN, step=STEP, ratio_min=RMIN,
               ratio_max=RMAX, b=B, a=A, in_scale=SI, in_zp=ZI, out_scale=SO, out_zp=ZO, threshold=THR,
               n_raw=n, n_mav=len(mav), n_windows=len(gold)), open(f'{hd}/golden_meta.json', 'w'), indent=1)
print(f'golden: {n} raw samples -> {len(mav)} MAV -> {len(xs)} normalised -> {len(gold)} windows; '
      f'cal mean {np.round(cal, 3)}; anomalous windows: {sum(g[3] for g in gold)}')

# ---------------- 2) on-board self-test windows ----------------
Xt = np.load(f'{OUT}/preprocessed_windows.npz')['X_test']
errs = np.array([mse(x, run_q(quantize(x))) for x in Xt])
order = np.argsort(errs)
sel = [('real test window, lowest error', Xt[order[0]]),
       ('real test window, median error', Xt[order[len(order) // 2]]),
       ('real test window, 99th-pct error', Xt[order[int(0.99 * len(order))]]),
       ('real test window, highest error', Xt[order[-1]])]
mid = Xt[order[len(order) // 2]]
sel += [('SYNTHETIC: median window, amplitude x2 (+ln2)', np.clip(mid + np.log(2.0), np.log(RMIN), np.log(RMAX))),
        ('SYNTHETIC: median window, amplitude x4 (+ln4)', np.clip(mid + np.log(4.0), np.log(RMIN), np.log(RMAX))),
        ('SYNTHETIC: flat window (all channels = calibration mean)', np.zeros_like(mid))]
lines = ['// Auto-generated by tools/gen_reference.py from the Colab model and Colab test windows.',
         '// Expected MSE computed in Python with TFLite reference kernels, float input x (as the threshold).',
         '#pragma once', '#include <stdint.h>', f'#define EMG_N_TEST_WINDOWS {len(sel)}',
         'typedef struct { const char *label; float x[96]; float expected_mse; uint8_t expected_anomaly; } emg_test_window_t;',
         'static const emg_test_window_t g_emg_test_windows[EMG_N_TEST_WINDOWS] = {']
for label, x in sel:
    e = mse(x.astype(np.float32), run_q(quantize(x.astype(np.float32))))
    vals = ', '.join(f'{v:.7f}f' for v in x.astype(np.float32).reshape(-1))
    lines.append(f'  {{"{label}", {{{vals}}}, {e:.7f}f, {int(e > THR)}}},')
    print(f'  self-test window: {label:58s} mse {e:.6f} -> {"ANOMALY" if e > THR else "NORMAL"}')
lines.append('};')
open(f'{PROJ}/main/include/emg_test_windows.h', 'w').write('\n'.join(lines) + '\n')
print('wrote main/include/emg_test_windows.h')
