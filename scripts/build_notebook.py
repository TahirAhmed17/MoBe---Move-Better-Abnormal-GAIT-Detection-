"""Builds EMG_Gait_Anomaly_TinyML.ipynb from the cell list below.

Run:  python scripts/build_notebook.py
Each cell is ("md", text) or ("code", source).
"""
import nbformat as nbf
from pathlib import Path

C = []
md = lambda s: C.append(("md", s.strip("\n")))
code = lambda s: C.append(("code", s.strip("\n")))

# =====================================================================
md(r"""
# EMG-Based Gait Anomaly Detection Using TinyML

**Hardware target:** Neuro PlayGround (NPG) Lite Explorer — ESP32‑C6, 3 EMG channels, Chords firmware
**Training data:** PhysioNet *Multimodal Gait Dataset* v1.0.0 (EMG only)
**Method:** small unsupervised autoencoder → reconstruction error → threshold → *Normal / Anomalous*

| Our channel | Muscle | Purpose |
|---|---|---|
| CH1 | Right Tibialis Anterior (R‑TA) | foot lifting (swing phase) |
| CH2 | Right Gastrocnemius, medial head (R‑GM) | calf activation / push‑off |
| CH3 | Left Tibialis Anterior (L‑TA) | opposite‑leg foot lifting, left/right symmetry |

### How to read this notebook
Every section has (1) a short explanation, (2) code that runs top‑to‑bottom, (3) the printed/plotted result.
All numbers in the text cells marked *“see output above”* come from the executed code — nothing is typed in by hand.

### Honesty rules followed throughout
* The dataset contains **only healthy participants**. There are **no real abnormal‑gait recordings** here.
* Section 13 tests the detector with **synthetic (artificial) perturbations** of held‑out healthy signals.
  Those results show that the *mechanism* works; they are **not** clinical accuracy.
* Nothing has been deployed on the ESP32 in this notebook. Section 16 *prepares* the deployment files.

## 1. Project introduction — the pipeline

```
Training (this notebook):
 PhysioNet EMG (MAV, 16.05 Hz) → pick 3 muscles → per-recording calibration normalisation
   → 2-s windows (32 samples × 3 ch) → autoencoder → reconstruction error → threshold

Device (ESP32-C6, to be done on hardware):
 raw EMG 500 Hz ×3 → high-pass + rectify + 62-ms mean (= MAV @ ~16 Hz) → calibration normalisation
   → 32-sample window → INT8 TFLite-Micro autoencoder → reconstruction error → compare with threshold
   → Normal / Anomalous
```
""")

# =====================================================================
md(r"""
## 2. Environment setup
Works both in **Google Colab** and locally. In Colab nothing needs installing — TensorFlow, pandas,
scikit‑learn and matplotlib are pre‑installed.

*Local‑Mac note:* on some macOS Python installs, `pyarrow` (an optional pandas add‑on) and TensorFlow bundle
two different copies of the Abseil library and dead‑lock when loaded together. The cell blocks `pyarrow`
**only on macOS**; pandas works fine without it. This has no effect in Colab.

*Plots:* inside a notebook (Colab or Jupyter) every figure is shown inline **and** saved as a PNG in
`outputs/figures/`. When the code runs as a plain Python script, figures are only saved.

*TFLite interpreter:* TensorFlow has deprecated its built‑in `tf.lite.Interpreter` in favour of the
**LiteRT** package `ai-edge-litert` (same interpreter, new home). The cell uses LiteRT if it is installed,
otherwise TensorFlow's built‑in interpreter, and in Colab installs LiteRT automatically if neither exists.
The *converter* (`tf.lite.TFLiteConverter`) is still part of TensorFlow.
""")
code(r"""
import sys, os, re, io, json, time, glob, shutil, platform, subprocess
IN_COLAB = 'google.colab' in sys.modules
IN_NOTEBOOK = 'ipykernel' in sys.modules           # Colab and Jupyter both run on ipykernel
if not IN_COLAB and sys.platform == 'darwin':
    sys.modules['pyarrow'] = None          # local macOS workaround (see text above)

import numpy as np
import pandas as pd
import matplotlib
if not IN_NOTEBOOK:
    matplotlib.use('Agg')                   # plain script: no display, figures are only saved
import matplotlib.pyplot as plt
import requests
import tensorflow as tf
from sklearn.metrics import roc_auc_score

def load_tflite_interpreter():
    # Returns (Interpreter class, OpResolverType enum, source name).
    try:
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
        return Interpreter, OpResolverType, 'ai_edge_litert (LiteRT)'
    except ImportError:
        pass
    if hasattr(tf.lite, 'Interpreter'):
        return tf.lite.Interpreter, tf.lite.experimental.OpResolverType, 'tf.lite (built into TensorFlow, deprecated)'
    if IN_COLAB:   # TensorFlow without the old interpreter and no LiteRT yet -> install LiteRT
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ai-edge-litert'], check=True)
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
        return Interpreter, OpResolverType, 'ai_edge_litert (LiteRT, installed now)'
    raise ImportError('No TFLite interpreter found: run  pip install ai-edge-litert')

TFLiteInterpreter, OpResolverType, INTERPRETER_SOURCE = load_tflite_interpreter()

SEED = 42
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

# ---- folders -------------------------------------------------------
BASE = '/content/emg_tinyml' if IN_COLAB else os.path.abspath('.')
DATA_DIR = os.path.join(BASE, 'data', 'EMG_Data')
OUT = os.path.join(BASE, 'outputs')
FIG, MODELS, DEPLOY = (os.path.join(OUT, d) for d in ('figures', 'models', 'deployment'))
for d in (DATA_DIR, FIG, MODELS, DEPLOY):
    os.makedirs(d, exist_ok=True)

def savefig(name):
    path = os.path.join(FIG, name)
    plt.savefig(path, dpi=120, bbox_inches='tight')
    print('saved figure ->', os.path.relpath(path, BASE))
    if IN_NOTEBOOK:
        plt.show()                          # display inline (Colab / Jupyter)
    plt.close()

RESULTS = {}   # every important number is stored here and written to outputs/results.json

print('Running in Colab:', IN_COLAB, '| inside a notebook:', IN_NOTEBOOK)
print('TFLite interpreter:', INTERPRETER_SOURCE)
print('Python', platform.python_version(), '| TensorFlow', tf.__version__, '| pandas', pd.__version__,
      '| numpy', np.__version__)
print('Project folder:', BASE)
""")

# =====================================================================
md(r"""
## 3. Dataset download — EMG files only
The full PhysioNet archive is ~6.5 GB (mostly EEG, IMU and force‑plate data). PhysioNet also serves every
file individually, so we read the `EMG_Data/` folder listing and download **only** the EMG CSVs
(169 files, ≈ 48 MB) plus the small `subject-info.csv`. Files that already exist are skipped, and failed
downloads are retried.
""")
code(r"""
ROOT_URL = 'https://physionet.org/files/multimodal-gait-dataset/1.0.0/Dataset/'
EMG_URL = ROOT_URL + 'EMG_Data/'

def get(url, tries=5, timeout=60):
    for k in range(tries):
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            return r.content
        except Exception as e:
            print(f'  retry {k+1}/{tries} for {url.split("/")[-1]}: {e}')
            time.sleep(2 * (k + 1))
    raise RuntimeError('download failed: ' + url)

listing = get(EMG_URL).decode()
remote_files = sorted(set(re.findall(r'href="(EMG_S\d+_[\d.]+\.csv)"', listing)))
print('EMG CSV files listed on PhysioNet:', len(remote_files))

t0, n_new = time.time(), 0
for fname in remote_files + ['README.txt']:
    dst = os.path.join(DATA_DIR, fname)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        continue
    with open(dst, 'wb') as f:
        f.write(get(EMG_URL + fname))
    n_new += 1
info_path = os.path.join(BASE, 'data', 'subject-info.csv')
if not os.path.exists(info_path):
    open(info_path, 'wb').write(get(ROOT_URL + 'subject-info.csv'))

local = sorted(glob.glob(os.path.join(DATA_DIR, 'EMG_S*.csv')))
size_mb = sum(os.path.getsize(f) for f in local) / 1e6
print(f'downloaded {n_new} new files in {time.time()-t0:.1f}s; local EMG files: {len(local)} ({size_mb:.1f} MB)')
assert len(local) == len(remote_files) == 169, 'unexpected number of EMG files'
""")

# =====================================================================
md(r"""
## 4. Dataset exploration
We check, for **every** file: column headers, data types, missing values, number of rows, time stamps and the
sampling frequency implied by the time stamps.
""")
code(r"""
print(open(os.path.join(DATA_DIR, 'README.txt'), encoding='utf-8', errors='replace').read()[:1200])
example = pd.read_csv(local[0])
print('\nExample file:', os.path.basename(local[0]), '| shape', example.shape)
print('\nColumn headers (index: name):')
for i, c in enumerate(example.columns):
    print(f'  {i:2d}: {c}')
print('\ndtypes:', dict(example.dtypes.astype(str).value_counts()))
example.head()
""")
code(r"""
rows, header_sets, raw = [], set(), {}
for f in local:
    df = pd.read_csv(f)
    header_sets.add(tuple(df.columns))
    m = re.match(r'EMG_S(\d+)_([\d.]+)\.csv', os.path.basename(f))
    subj, speed = int(m[1]), float(m[2])
    t = df.iloc[:, 0].to_numpy()
    dt = np.diff(t)
    vals = df.iloc[:, 1:].to_numpy()
    zero_rows = np.where((vals == 0).any(axis=1))[0]
    raw[(subj, speed)] = df
    rows.append(dict(file=os.path.basename(f), subject=subj, speed=speed, n_rows=len(df),
                     t_first=t[0], t_last=t[-1], dt_median=np.median(dt), dt_min=dt.min(), dt_max=dt.max(),
                     n_nan=int(df.isna().sum().sum()), n_negative=int((vals < 0).sum()),
                     n_zero_rows=len(zero_rows),
                     zero_rows_at_end=bool(len(zero_rows) == 0 or zero_rows.min() >= len(df) - 10)))
files_df = pd.DataFrame(rows).sort_values(['subject', 'speed']).reset_index(drop=True)
files_df.to_csv(os.path.join(OUT, 'file_inventory.csv'), index=False)

FS = 1.0 / files_df.dt_median.median()
print('identical header in all files :', len(header_sets) == 1)
print('missing values (NaN) in total :', files_df.n_nan.sum())
print('negative values in total      :', files_df.n_negative.sum())
print(f'sample interval dt            : min {files_df.dt_min.min():.7f}s  max {files_df.dt_max.max():.7f}s')
print(f'=> sampling frequency FS      : {FS:.4f} Hz (identical in every file: '
      f'{np.allclose(files_df.dt_min, files_df.dt_max) and files_df.dt_median.nunique()==1})')
print(f'recording length              : {files_df.t_last.min():.1f}–{files_df.t_last.max():.1f} s '
      f'({files_df.n_rows.min()}–{files_df.n_rows.max()} rows)')
print('rows containing zeros         :', files_df.n_zero_rows.sum(),
      '| all of them in the last 10 rows of a file:', files_df.zero_rows_at_end.all())
print('\nparticipants:', files_df.subject.nunique(), '| recordings per speed:',
      files_df.groupby('speed').size().to_dict())

documented_missing = {'S3_0.75', 'S3_1', 'S8_0.5', 'S11_1', 'S43_1', 'S50_0.5', 'S50_0.75', 'S50_1'}
have = {f"S{r.subject}_{r.speed:g}" for r in files_df.itertuples()}
expected = {f"S{s}_{v:g}" for s in range(1, 60) for v in (0.5, 0.75, 1.0)}
print('missing recordings found   :', sorted(expected - have))
print('matches PhysioNet README   :', (expected - have) == documented_missing)
RESULTS['dataset'] = dict(n_files=len(files_df), n_participants=int(files_df.subject.nunique()),
                          sampling_hz=round(FS, 4), sample_interval_s=float(1/FS),
                          missing_recordings=sorted(expected - have))
""")
md(r"""
**What we verified (see output above):**
* All 169 files share one header: a time column `X [s]` + 12 columns named like
  `R TIBIALIS ANTERIOR: EMG 1->MAV [Volts]`. So values are **MAV (mean absolute value) in volts**, as documented.
* **Sampling frequency ≈ 16.05 Hz** (one value every 62.3 ms), perfectly uniform in all files. This is *not*
  raw EMG (which needs ≥ 1000 Hz) — it is an already‑computed amplitude envelope.
* No NaNs, no negative values. A few rows of exact zeros exist **only at the very end** of files — this is
  padding written by the export software, not muscle activity, and is removed in Section 7.
* 58 participants (S50 has no EMG at all), 169 recordings; the missing recordings exactly match the README.
""")

# =====================================================================
md(r"""
## 5. Channel selection
We select columns **by their header text**, not by position, and then confirm that the positions match the
expected dataset EMG numbers (1, 7, 2).
""")
code(r"""
CHANNELS = [  # (our channel, header text to search for, expected dataset EMG number)
    ('CH1 R-TA', 'R TIBIALIS ANTERIOR', 1),
    ('CH2 R-GM', 'R GASTROCNEMIUS MEDIAL HEAD', 7),
    ('CH3 L-TA', 'L TIBIALIS ANTERIOR', 2),
]
CH_NAMES = [c[0] for c in CHANNELS]
cols = list(example.columns)
SEL_COLS = []
for ours, key, emg_no in CHANNELS:
    match = [c for c in cols if c.upper().startswith(key + ':')]
    assert len(match) == 1, (key, match)
    col = match[0]
    assert f'EMG {emg_no}->' in col and cols.index(col) == emg_no, col
    SEL_COLS.append(col)
    print(f'{ours:9s} <- CSV column index {cols.index(col):2d}  "{col}"')
RESULTS['channel_mapping'] = {o: c for (o, _, _), c in zip(CHANNELS, SEL_COLS)}
""")

# =====================================================================
md(r"""
## 6. Signal visualisation
Ten seconds of one participant at the three speeds. A healthy gait shows clear repeating bursts:
the tibialis anterior (TA) fires around heel‑strike/swing, the gastrocnemius (GM) during push‑off,
and the left TA is offset by roughly half a stride from the right TA.
""")
code(r"""
def plot_rec(ax, subj, speed, seconds=10, scale=1e6):
    df = raw[(subj, speed)]
    d = df[df.iloc[:, 0] <= seconds]
    for col, name in zip(SEL_COLS, CH_NAMES):
        ax.plot(d.iloc[:, 0], d[col] * scale, label=name, lw=1.2)
    ax.set_title(f'S{subj} @ {speed} m/s'); ax.set_ylabel('MAV (µV)')

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
for ax, sp in zip(axes, (0.5, 0.75, 1.0)):
    plot_rec(ax, 10, sp)
axes[0].legend(loc='upper right', ncol=3); axes[-1].set_xlabel('time (s)')
plt.suptitle('Selected channels, participant S10, first 10 s'); plt.tight_layout()
savefig('01_signals_S10_three_speeds.png')

# stride period estimate (autocorrelation of R-TA) -> needed to choose the window length
def stride_period(x):
    s = x - x.mean(); ac = np.correlate(s, s, 'full')[len(s) - 1:]
    lo, hi = int(0.6 * FS), int(2.5 * FS)
    return (np.argmax(ac[lo:hi]) + lo) / FS
sp = pd.DataFrame([(k[1], stride_period(v[SEL_COLS[0]].to_numpy())) for k, v in raw.items()],
                  columns=['speed', 'stride_s'])
stride_tbl = sp.groupby('speed').stride_s.median().round(2)
print('median stride period (s) per speed:', stride_tbl.to_dict())
RESULTS['median_stride_period_s'] = {str(k): v for k, v in stride_tbl.items()}
""")

# =====================================================================
md(r"""
## 7. Preprocessing

### 7.1 What we do **not** do, and why
The values are already **MAV envelopes** (rectified + averaged EMG). The usual raw‑EMG steps —
20–450 Hz band‑pass, 50 Hz notch, full‑wave rectification — would be wrong here:
* the signal is ≥ 0 already, so rectifying does nothing;
* at 16 Hz sampling there is no 20–450 Hz content left to filter, and a 50 Hz notch is above the Nyquist
  frequency (8 Hz).
So we apply **no filtering**. The MAV curves are already smooth enough (Section 6).

### 7.2 Cleaning
1. Remove the trailing zero padding rows.
2. **Quality screen:** for each recording and channel we take log10(mean MAV) and compute a robust z‑score
   (median/MAD across all recordings). A recording is excluded if any channel has |z| > 5, i.e. an amplitude
   far outside every other participant — typically an electrode/contact problem. Low‑periodicity recordings are
   **kept**: irregular steps at slow treadmill speeds are normal healthy variability.
""")
code(r"""
recs = []
for (subj, speed), df in sorted(raw.items()):
    x = df[SEL_COLS].to_numpy(np.float64)
    keep = len(x)
    while keep > 0 and (x[keep - 1] == 0).any():   # strip trailing padding rows
        keep -= 1
    recs.append(dict(subject=subj, speed=speed, x=x[:keep], n_trimmed=len(x) - keep))
print('rows trimmed (padding):', sum(r['n_trimmed'] for r in recs),
      '| zeros left:', sum(int((r['x'] == 0).sum()) for r in recs))

logm = np.log10(np.array([r['x'].mean(0) for r in recs]))
med = np.median(logm, 0); mad = 1.4826 * np.median(np.abs(logm - med), 0)
Z = (logm - med) / mad
Z_LIMIT = 5.0
for r, z in zip(recs, Z):
    r['quality_z'] = z
    r['excluded'] = bool((np.abs(z) > Z_LIMIT).any())
q = pd.DataFrame([dict(subject=r['subject'], speed=r['speed'],
                       **{f'z_{n}': round(v, 1) for n, v in zip(CH_NAMES, r['quality_z'])},
                       **{f'mean_uV_{n}': round(v * 1e6, 1) for n, v in zip(CH_NAMES, r['x'].mean(0))},
                       excluded=r['excluded']) for r in recs])
q.to_csv(os.path.join(OUT, 'quality_screen.csv'), index=False)
print(f'\nrecordings with any |z| > {Z_LIMIT} (excluded):')
print(q[q.excluded].to_string(index=False))
EXCLUDED = sorted({(r['subject'], r['speed']) for r in recs if r['excluded']})
RESULTS['excluded_recordings'] = [f'S{s}_{v}' for s, v in EXCLUDED]

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
plot_rec(axes[0], 10, 1.0); plot_rec(axes[1], 53, 1.0)
axes[0].legend(ncol=3); axes[1].set_xlabel('time (s)')
axes[1].set_title('S53 @ 1.0 m/s — R-GM ~30-50x larger than typical and irregular (excluded)')
plt.tight_layout(); savefig('02_quality_excluded_example.png')
""")
md(r"""
### 7.3 Normalisation — per‑recording *calibration* normalisation
**Problem:** absolute MAV amplitude depends on electrode position, skin, fat layer and amplifier gain.
Between participants it varies by > 10× (see the `mean_uV_*` columns above). Our NPG Lite also measures in
**ADC counts with a different gain** from the Delsys system, so volts from the dataset can never be compared
directly with device values.

**Solution:** for every recording we use its **first 20 seconds as a calibration period**, divide each
channel by its mean over that period, and take the natural logarithm:

  `ratio = MAV[t, ch] / mean(MAV[0..20 s, ch])`, clipped to `[0.05, 20]`
  `x_norm = ln(ratio)`  → values in about `[-3, +3]`, where **0 = “this person’s average activation”**.

* **Why divide?** It removes the person‑/electrode‑/gain‑specific scale.
* **Why the logarithm?** EMG amplitude behaves multiplicatively (its histogram is symmetric on a log axis,
  see the left plot below). Without the log, a muscle working at *half* strength produces *smaller* numbers and
  therefore a *smaller* reconstruction error — the autoencoder would be nearly blind to weaker activation.
  With the log, “×0.5” and “×2” are equally large deviations (±0.69). This was confirmed on the validation
  participants in Section 10.
* The clip limits (0.05 and 20) only guard against log(0) and electrode spikes; they are almost never reached.
* The same operation is easy on the ESP32: walk normally for 20 s → store 3 means → divide → `logf`.
* This makes the dataset (volts) and the device (ADC counts) **compatible** because the unknown gain cancels.
* It preserves the **timing relationship between the three channels**, since all channels share the same
  windows and are not shuffled independently.
* Trade‑off (documented limitation): a change that is already present during calibration cannot be detected;
  the detector finds *deviations from the user's own calibration walk*.
""")
code(r"""
CAL_SECONDS = 20.0
CAL_SAMPLES = int(round(CAL_SECONDS * FS))
RATIO_MIN, RATIO_MAX = 0.05, 20.0

def calibration_means(x):
    return x[:CAL_SAMPLES].mean(axis=0)

def normalise(x, cal_mean, log=True):
    ratio = np.clip(x / cal_mean, RATIO_MIN, RATIO_MAX)
    return (np.log(ratio) if log else ratio).astype(np.float32)

for r in recs:
    r['cal_mean'] = calibration_means(r['x'])
    r['xn'] = normalise(r['x'], r['cal_mean'])

good = [r for r in recs if not r['excluded']]
allx = np.concatenate([r['xn'] for r in good])
print('calibration samples:', CAL_SAMPLES, f'({CAL_SECONDS:.0f} s)')
print('normalised value percentiles [0.1, 1, 50, 99, 99.9]:')
lo, hi = np.log(RATIO_MIN), np.log(RATIO_MAX)
for i, n in enumerate(CH_NAMES):
    print(f'  {n}: {np.percentile(allx[:, i], [0.1, 1, 50, 99, 99.9]).round(2)}  '
          f'| clipped low {np.mean(allx[:, i] <= lo + 1e-6)*100:.3f}%  high {np.mean(allx[:, i] >= hi - 1e-6)*100:.3f}%')

fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
allraw = np.concatenate([r['x'] for r in good]) * 1e6
for i, n in enumerate(CH_NAMES):
    axes[0].hist(np.log10(allraw[:, i]), bins=80, alpha=.5, label=n)
    axes[1].hist(allx[:, i], bins=80, range=(-3, 3), alpha=.5, label=n)
axes[0].set_xlabel('log10 MAV (µV) — before (all participants pooled)')
axes[1].set_xlabel('ln(MAV / calibration mean) — after')
axes[0].legend(); plt.tight_layout(); savefig('03_normalisation_histograms.png')
""")
md(r"""
### 7.4 Hardware compatibility: raw EMG (device) vs MAV (dataset)
We inspected the official Chords firmware for the NPG Lite
([`NPG-LITE-Serial.ino`](https://github.com/upsidedownlabs/Chords-Arduino-Firmware)):
`SAMP_RATE 500.0`, `analogReadResolution(12)`, 3 channels, packets of raw 12‑bit samples over serial/BLE.
**So the device sends raw EMG at 500 Hz, not MAV.**

To feed the model the same kind of signal it was trained on, the ESP32 must compute MAV itself:

| step | dataset (Delsys) | ESP32 (our plan) |
|---|---|---|
| raw sampling | ~2 kHz (Delsys) | 500 Hz, 12‑bit |
| filtering | Delsys internal (20–450 Hz) | 2nd‑order high‑pass 20 Hz (+ optional 50 Hz notch) |
| rectify + average | MAV every 62.3 ms | \|x\| averaged over 31 samples = 62 ms → 16.13 Hz |
| amplitude units | volts | ADC counts → removed by calibration normalisation |
| model input | ln(MAV / calibration mean) | identical formula, computed with `logf` |

Remaining, **unverified** differences (must be checked on hardware):
* 500 Hz sampling only captures EMG up to 250 Hz, so MAV levels differ from Delsys — the calibration
  normalisation removes the *scale* difference but not necessarily small *shape* differences.
* The exact Delsys MAV window/overlap is not documented in the dataset; we assume one non‑overlapping 62.3 ms
  window per sample, which matches the time stamps.
* 16.13 Hz vs 16.05 Hz is a 0.5 % timing difference — negligible for a 2 s window.

The reference implementation below is mirrored line‑by‑line in the ESP32 sketch (Section 16).
It is demonstrated on a **synthetic** raw signal only (we have no NPG recordings yet).
""")
code(r"""
DEVICE_FS = 500.0
MAV_BLOCK = 31          # 31 samples @ 500 Hz = 62 ms  -> 16.13 Hz MAV, matches dataset's 62.3 ms
HP_CUTOFF = 20.0

def biquad_highpass_coeffs(fc, fs, q=0.7071):
    # RBJ cookbook 2nd-order high-pass (identical formula used in the C++ sketch)
    w0 = 2 * np.pi * fc / fs; alpha = np.sin(w0) / (2 * q); c = np.cos(w0)
    b = np.array([(1 + c) / 2, -(1 + c), (1 + c) / 2]); a = np.array([1 + alpha, -2 * c, 1 - alpha])
    return b / a[0], a / a[0]

def raw_to_mav(raw_adc, fs=DEVICE_FS, block=MAV_BLOCK):
    # raw_adc: (n, 3) ADC counts. Returns (n//block, 3) MAV in ADC counts.
    b, a = biquad_highpass_coeffs(HP_CUTOFF, fs)
    y = np.zeros_like(raw_adc, dtype=np.float64)
    x1 = x2 = y1 = y2 = np.zeros(raw_adc.shape[1])
    for n in range(len(raw_adc)):                    # direct-form I, sample by sample like on the MCU
        x0 = raw_adc[n].astype(np.float64)
        y0 = b[0] * x0 + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
        x2, x1, y2, y1 = x1, x0, y1, y0
        y[n] = y0
    nb = len(y) // block
    return np.abs(y[:nb * block]).reshape(nb, block, -1).mean(axis=1)

# --- demonstration on SYNTHETIC raw EMG (bursts of noise at a 1.1 s stride + DC offset of a 12-bit ADC) ---
rng = np.random.default_rng(0)
t = np.arange(int(6 * DEVICE_FS)) / DEVICE_FS
env = np.stack([1 + 4 * np.exp(-((t % 1.1 - c) ** 2) / 0.006) for c in (0.1, 0.55, 0.65)], 1)
synthetic_raw = 2048 + 20 * env * rng.standard_normal(env.shape) + 30 * np.sin(2 * np.pi * 1.0 * t)[:, None]
mav = raw_to_mav(synthetic_raw)
print('synthetic raw:', synthetic_raw.shape, '-> MAV:', mav.shape, f'at {DEVICE_FS / MAV_BLOCK:.2f} Hz')
fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
ax[0].plot(t, synthetic_raw[:, 0], lw=.5); ax[0].set_title('SYNTHETIC raw ADC signal, channel 1 (not real data)')
ax[1].plot(np.arange(len(mav)) * MAV_BLOCK / DEVICE_FS, mav); ax[1].set_title('raw_to_mav output (3 channels)')
ax[1].set_xlabel('time (s)'); plt.tight_layout(); savefig('04_device_raw_to_mav_synthetic_demo.png')
""")

# =====================================================================
md(r"""
## 8. Windowing
* Window = **32 samples × 3 channels** = 1.99 s. The longest median stride (0.5 m/s) is ≈ 1.5 s, so every
  window contains at least one complete gait cycle at every speed.
* Step = 8 samples → **75 % overlap** (a new decision every ~0.5 s on the device).
* Windows are cut **inside each recording only**, so no window mixes two participants or two speeds.
* A 64‑sample (4 s) window is also tested in Section 10.
""")
code(r"""
WINDOW = 32
STEP = 8

def make_windows(xn, window=WINDOW, step=STEP):
    starts = range(0, len(xn) - window + 1, step)
    return np.stack([xn[s:s + window] for s in starts]).astype(np.float32), np.array(list(starts))

for r in recs:
    r['win'], r['win_start'] = make_windows(r['xn'])
n_total = sum(len(r['win']) for r in good)
print(f'sampling frequency : {FS:.3f} Hz')
print(f'window             : {WINDOW} samples = {WINDOW / FS:.2f} s, shape ({WINDOW}, 3)')
print(f'step / overlap     : {STEP} samples = {STEP / FS:.2f} s / {100 * (1 - STEP / WINDOW):.0f}% overlap')
print(f'windows per recording: {min(len(r["win"]) for r in good)}–{max(len(r["win"]) for r in good)}')
print(f'total windows (non-excluded recordings): {n_total}')
RESULTS['windowing'] = dict(window_samples=WINDOW, window_s=round(WINDOW / FS, 3), step_samples=STEP,
                            overlap_pct=100 * (1 - STEP / WINDOW), total_windows=int(n_total))
""")

# =====================================================================
md(r"""
## 9. Train / validation / test split — **by participant**
Windows from the same person are very similar, and overlapping windows share 75 % of their samples.
Splitting windows at random would put near‑copies into both training and testing (data leakage) and make the
model look better than it is. We therefore split **participants**:

* **Test set — 9 participants.** Locked away; used only for the final numbers in Sections 12–15.
* **Development set — the other 48 participants**, divided into **5 folds** (≈ 9–10 people each).
  * Section 10 (model choice): fold 0 = validation, folds 1–4 = training.
  * Sections 11–12 (threshold): 5‑fold **cross‑validation** — each fold is scored by a model that never saw
    those people, so we get honest “unseen‑person” errors for all 48 participants. The anomaly threshold is
    computed from these 48 people instead of only 9, which makes it much more stable.
  * The **final deployed model** is trained on all 48 development participants.

All three speeds of a participant stay together. The excluded S53 recordings are in no set.
""")
code(r"""
subjects = np.array(sorted({r['subject'] for r in good}))
perm = np.random.default_rng(SEED).permutation(subjects)
TEST_S = set(perm[:9].tolist())
DEV_S = perm[9:].tolist()
N_FOLDS = 5
FOLD_OF = {s: i % N_FOLDS for i, s in enumerate(DEV_S)}
for r in recs:
    r['split'] = 'excluded' if r['excluded'] else ('test' if r['subject'] in TEST_S else 'dev')
    r['fold'] = FOLD_OF.get(r['subject'], -1) if r['split'] == 'dev' else -1
assert not TEST_S & set(DEV_S)

def stack(cond, key='win'):
    return np.concatenate([r[key] for r in recs if cond(r)])
dev_recs = [r for r in recs if r['split'] == 'dev']
test_recs = [r for r in recs if r['split'] == 'test']
X_dev, X_test = stack(lambda r: r['split'] == 'dev'), stack(lambda r: r['split'] == 'test')

print(f'test : {len(TEST_S)} participants, {len(test_recs)} recordings, {len(X_test)} windows  {sorted(TEST_S)}')
print(f'dev  : {len(DEV_S)} participants, {len(dev_recs)} recordings, {len(X_dev)} windows')
for k in range(N_FOLDS):
    ss = sorted(s for s in DEV_S if FOLD_OF[s] == k)
    print(f'   fold {k}: {len(ss)} participants, {sum(len(r["win"]) for r in dev_recs if r["fold"] == k):5d} windows  {ss}')
split_df = pd.DataFrame([(r['subject'], r['speed'], r['split'], r['fold']) for r in recs],
                        columns=['subject', 'speed', 'split', 'fold'])
split_df.to_csv(os.path.join(OUT, 'participant_split.csv'), index=False)
np.savez_compressed(os.path.join(OUT, 'preprocessed_windows.npz'), X_dev=X_dev, X_test=X_test,
                    dev_fold=np.concatenate([np.full(len(r['win']), r['fold']) for r in dev_recs]))
print('saved preprocessed windows -> outputs/preprocessed_windows.npz')
RESULTS['split'] = dict(test=sorted(map(int, TEST_S)), dev=sorted(map(int, DEV_S)), n_folds=N_FOLDS,
                        n_windows=dict(dev=len(X_dev), test=len(X_test)))
""")

# =====================================================================
md(r"""
## 10. Autoencoder architecture
An autoencoder squeezes the 96 input numbers (32 × 3) through a small **bottleneck** and tries to rebuild
them. Trained only on healthy walking, it learns to rebuild *typical* activation patterns well; unusual
patterns are rebuilt badly → **large reconstruction error = possible anomaly**.

Candidates (all small enough for the ESP32‑C6):
* **Dense AE** — Flatten → Dense(hidden) → Dense(bottleneck) → Dense(hidden) → Dense(96) → Reshape.
  Uses only `FULLY_CONNECTED` and `RESHAPE`, the best‑supported and fastest ops in TFLite Micro.
* **Conv1D AE** — far fewer weights (convolutions share weights over time); needs `CONV_2D` and
  `TRANSPOSE_CONV`, which TFLite Micro also supports for INT8 (verified in Section 16).

**How we choose (validation participants of fold 0 only — the test set is not touched):**
the job of the model is to *separate* normal from deviating windows, so besides the validation MSE we also
measure the **ROC‑AUC** between clean validation windows and the synthetic perturbations of Section 13
(AUC 0.5 = cannot tell apart, 1.0 = perfect). The configuration with the highest **mean AUC** is used.

The first cell defines helper functions that are re‑used later: model builders, training, the synthetic
perturbations (explained in Section 13) and the TFLite conversion with a **fixed batch size of 1** (a dynamic
batch dimension would add extra `SHAPE/STRIDED_SLICE/PACK` ops to the micro‑controller model).
""")
code(r"""
EPOCHS, LR, BATCH = 150, 3e-3, 128

def dense_ae(window=WINDOW, hidden=64, bottleneck=8, name=None):
    inp = tf.keras.Input((window, 3), name='emg_window')
    x = tf.keras.layers.Flatten()(inp)
    x = tf.keras.layers.Dense(hidden, activation='relu', name='enc_1')(x)
    x = tf.keras.layers.Dense(bottleneck, activation='relu', name='bottleneck')(x)
    x = tf.keras.layers.Dense(hidden, activation='relu', name='dec_1')(x)
    x = tf.keras.layers.Dense(window * 3, name='dec_out')(x)
    out = tf.keras.layers.Reshape((window, 3), name='reconstruction')(x)
    return tf.keras.Model(inp, out, name=name or f'dense_ae_{hidden}_{bottleneck}')

def conv_ae(window=WINDOW, bottleneck=8, name=None):
    inp = tf.keras.Input((window, 3))
    x = tf.keras.layers.Conv1D(8, 5, strides=2, padding='same', activation='relu')(inp)
    x = tf.keras.layers.Conv1D(16, 5, strides=2, padding='same', activation='relu')(x)
    x = tf.keras.layers.Dense(bottleneck, activation='relu')(tf.keras.layers.Flatten()(x))
    x = tf.keras.layers.Reshape((window // 4, 16))(tf.keras.layers.Dense((window // 4) * 16, activation='relu')(x))
    x = tf.keras.layers.Conv1DTranspose(8, 5, strides=2, padding='same', activation='relu')(x)
    out = tf.keras.layers.Conv1DTranspose(3, 5, strides=2, padding='same')(x)
    return tf.keras.Model(inp, out, name=name or f'conv1d_ae_{bottleneck}')

def fit(model, Xtr, Xva=None, epochs=EPOCHS):
    # Fixed number of epochs (no early stopping), learning rate halved when the TRAINING loss plateaus.
    # Validation data, if given, is only monitored, never used for decisions inside training.
    model.compile(tf.keras.optimizers.Adam(LR), loss='mse')
    cb = [tf.keras.callbacks.ReduceLROnPlateau(monitor='loss', factor=0.5, patience=10, min_lr=1e-5)]
    t0 = time.time()
    h = model.fit(Xtr, Xtr, validation_data=None if Xva is None else (Xva, Xva), epochs=epochs,
                  batch_size=BATCH, callbacks=cb, verbose=0, shuffle=True)
    return h.history, time.time() - t0

def recon_error(m, X):
    return np.mean((X - m.predict(X, batch_size=2048, verbose=0)) ** 2, axis=(1, 2))

# ---------- synthetic perturbations (applied to raw MAV AFTER the calibration period) ----------
def moving_average(v, n):
    return np.convolve(np.pad(v, (n // 2, n - 1 - n // 2), mode='edge'), np.ones(n) / n, mode='valid')
def shift(v, k):
    return np.concatenate([np.full(k, v[0]), v[:-k]])
PERTURBATIONS = {
    'amplitude x1.5 (all)':      lambda x, g: x * 1.5,
    'amplitude x2 (all)':        lambda x, g: x * 2.0,
    'amplitude x0.67 (all)':     lambda x, g: x / 1.5,
    'R-TA x0.5':                 lambda x, g: x * [0.5, 1, 1],
    'R-TA x0.25':                lambda x, g: x * [0.25, 1, 1],
    'noise sigma 0.3':           lambda x, g: x * np.exp(0.3 * g.standard_normal(x.shape)),
    'noise sigma 0.6':           lambda x, g: x * np.exp(0.6 * g.standard_normal(x.shape)),
    'R-GM shifted 0.3 s':        lambda x, g: np.column_stack([x[:, 0], shift(x[:, 1], 5), x[:, 2]]),
    'R-GM shifted 0.6 s':        lambda x, g: np.column_stack([x[:, 0], shift(x[:, 1], 10), x[:, 2]]),
    'R-TA bursts smoothed':      lambda x, g: np.column_stack([moving_average(x[:, 0], 32), x[:, 1], x[:, 2]]),
    'L/R imbalance (1.5 / 0.6)': lambda x, g: x * [1.5, 1, 0.6],
}

def scored_windows(xn, window=WINDOW, step=STEP):
    w, starts = make_windows(xn, window, step)
    return w[starts >= CAL_SAMPLES]                     # windows completely after the calibration period

def perturbation_eval(rec_list, err_fn, thr, log=True, window=WINDOW, step=STEP):
    # Returns a table: % of windows above threshold and ROC-AUC (clean vs perturbed) per perturbation.
    clean = np.concatenate([scored_windows(normalise(r['x'], r['cal_mean'], log), window, step) for r in rec_list])
    e_clean = err_fn(clean)
    rows = [dict(perturbation='none (clean healthy)', flagged_pct=np.mean(e_clean > thr) * 100,
                 median_err=np.median(e_clean), roc_auc=np.nan)]
    errs = {'clean': e_clean}
    for i, (name, fn) in enumerate(PERTURBATIONS.items()):
        Xp = []
        for j, r in enumerate(rec_list):
            x = r['x'].copy()
            x[CAL_SAMPLES:] = fn(x[CAL_SAMPLES:], np.random.default_rng(SEED + 1000 * i + j))
            Xp.append(scored_windows(normalise(x, r['cal_mean'], log), window, step))   # clean calibration
        e = err_fn(np.concatenate(Xp)); errs[name] = e
        auc = roc_auc_score(np.r_[np.zeros(len(e_clean)), np.ones(len(e))], np.r_[e_clean, e])
        rows.append(dict(perturbation=name, flagged_pct=np.mean(e > thr) * 100, median_err=np.median(e), roc_auc=auc))
    return pd.DataFrame(rows), errs, len(clean)

# ---------- TensorFlow Lite helpers (used in Sections 11, 14, 15) ----------
NO_DELEGATE = OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES   # plain reference kernels, like on an MCU

def to_tflite(model, rep_windows=None):
    # rep_windows=None -> float32 model; otherwise full-integer INT8 model calibrated on rep_windows.
    # clone with a fixed batch size of 1 (same weights) so the MCU graph has static shapes only
    fixed = tf.keras.models.clone_model(model, input_tensors=tf.keras.Input(model.input_shape[1:], batch_size=1))
    fixed.set_weights(model.get_weights())
    conv = tf.lite.TFLiteConverter.from_keras_model(fixed)
    if rep_windows is not None:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = lambda: ([rep_windows[i:i + 1]] for i in range(len(rep_windows)))
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()

class TFLiteRunner:
    # Runs a .tflite model window by window; handles int8 (de)quantisation exactly like the MCU will.
    def __init__(self, content):
        self.it = TFLiteInterpreter(model_content=content, experimental_op_resolver_type=NO_DELEGATE)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]; self.out = self.it.get_output_details()[0]
        self.int8 = self.inp['dtype'] == np.int8
    def predict(self, X):
        Y = np.empty_like(X, dtype=np.float32)
        si, zi = self.inp['quantization']; so, zo = self.out['quantization']
        for i in range(len(X)):
            x = X[i:i + 1]
            if self.int8:
                x = np.clip(np.round(x / si + zi), -128, 127).astype(np.int8)
            self.it.set_tensor(self.inp['index'], x); self.it.invoke()
            y = self.it.get_tensor(self.out['index'])
            Y[i] = (y.astype(np.float32) - zo) * so if self.int8 else y
        return Y
    def error(self, X):
        return np.mean((X - self.predict(X)) ** 2, axis=(1, 2))

def representative(X, n=1000, seed=SEED):
    return X[np.random.default_rng(seed).choice(len(X), min(n, len(X)), replace=False)]
print('helpers ready')
""")
code(r"""
# ---- architecture / normalisation / window experiment on fold 0 (validation participants) ----
exp_val_recs = [r for r in dev_recs if r['fold'] == 0]
exp_trn_recs = [r for r in dev_recs if r['fold'] != 0]
CANDIDATES = [  # (label, log-normalisation?, window, builder)
    ('ratio, dense 64-16', False, 32, lambda name=None: dense_ae(32, 64, 16, name)),
    ('log, dense 64-16',   True,  32, lambda name=None: dense_ae(32, 64, 16, name)),
    ('log, dense 64-8',    True,  32, lambda name=None: dense_ae(32, 64, 8, name)),
    ('log, dense 32-8',    True,  32, lambda name=None: dense_ae(32, 32, 8, name)),
    ('log, conv1d 8',      True,  32, lambda name=None: conv_ae(32, 8, name)),
    ('log, dense 64-8, 64-sample window', True, 64, lambda name=None: dense_ae(64, 64, 8, name)),
]
exp = []
for label, use_log, window, build in CANDIDATES:
    tf.keras.utils.set_random_seed(SEED)
    W = lambda rl: np.concatenate([make_windows(normalise(r['x'], r['cal_mean'], use_log), window, window // 4)[0] for r in rl])
    Xtr_e, Xva_e = W(exp_trn_recs), W(exp_val_recs)
    m = build()
    h, sec = fit(m, Xtr_e, Xva_e)
    thr = np.percentile(recon_error(m, Xva_e), 99)
    tab, _, _ = perturbation_eval(exp_val_recs, lambda X: recon_error(m, X), thr, use_log, window, window // 4)
    aucs = tab.roc_auc.dropna()
    exp.append(dict(config=label, params=m.count_params(), val_mse=round(h['val_loss'][-1], 4),
                    val_data_var=round(float(Xva_e.var()), 3), mean_auc=round(aucs.mean(), 3),
                    min_auc=round(aucs.min(), 3), seconds=round(sec, 1),
                    **{n: round(v, 2) for n, v in zip(tab.perturbation[1:], aucs)}))
    print(f"{label:36s} params={exp[-1]['params']:6d} val_mse={exp[-1]['val_mse']:.4f} mean_AUC={exp[-1]['mean_auc']:.3f} ({sec:.0f}s)")
exp_df = pd.DataFrame(exp)
exp_df.to_csv(os.path.join(OUT, 'architecture_experiment.csv'), index=False)
pd.set_option('display.width', 250)
exp_df.set_index('config').T
""")
code(r"""
best = exp_df.loc[exp_df.mean_auc.idxmax()]
ranked = exp_df.sort_values('mean_auc', ascending=False)[['config', 'params', 'mean_auc']]
print('ranking by mean validation AUC:\n', ranked.to_string(index=False))
print('\nselected configuration (rule: highest mean validation AUC):', best.config)
SELECTED = next(c for c in CANDIDATES if c[0] == best.config)
NORM_LOG, SEL_WINDOW = SELECTED[1], SELECTED[2]
# the rest of the notebook is written for log-normalised 32-sample windows; stop loudly if that ever changes
assert NORM_LOG and SEL_WINDOW == WINDOW, 'selected config needs a different preprocessing - adapt Sections 7-8'
build_model = lambda: SELECTED[3]('emg_gait_autoencoder')
tf.keras.utils.set_random_seed(SEED)
model = build_model()
model.summary()
LAYER_DESC = ' -> '.join(f"{l.__class__.__name__}{'(' + str(l.units) + ')' if hasattr(l, 'units') else ''}"
                         f"{'(' + str(l.filters) + ' filters, k=' + str(l.kernel_size[0]) + ', s=' + str(l.strides[0]) + ')' if hasattr(l, 'filters') else ''}"
                         for l in model.layers[1:])
print(LAYER_DESC)
RESULTS['architecture_experiment'] = exp_df[['config', 'params', 'val_mse', 'mean_auc', 'min_auc']].to_dict(orient='records')
RESULTS['model'] = dict(name=model.name, input_shape=[WINDOW, 3], output_shape=[WINDOW, 3],
                        selected_config=best.config, layers=LAYER_DESC,
                        params=int(model.count_params()), normalisation='ln(MAV / calibration mean)')
""")
md(r"""
**Reading the experiment table (validation participants only):**
* **ratio vs. log:** with the plain ratio, a uniform *decrease* of activation (`amplitude x0.67`) gets an
  AUC far **below** 0.5 — the model finds weaker signals *easier* to rebuild, so it would never flag them.
  The log normalisation fixes this.
* **Bottleneck 16 vs 8:** a wider bottleneck rebuilds almost everything, including deviations; 8 numbers
  force the model to learn only the typical patterns, which separates perturbations better.
* **4‑s window:** not better, and twice the memory and compute.
* **“R‑TA bursts smoothed”** stays near/below 0.5 for every model: a smoothed, burst‑free signal is simply
  *easier* to reconstruct. This is a real limitation of reconstruction‑error detectors (see Section 17).

**Selected:** the configuration printed above. In our run this was the **Conv1D autoencoder with
log normalisation** (≈ 3.7 k parameters). Its lead over the dense 64‑8 model is small (one validation fold),
so both are reasonable; we follow the rule we fixed in advance instead of picking by hand. A bonus: it is the
smallest model. Its ops (`CONV_2D`, `TRANSPOSE_CONV`, …) are checked against TFLite Micro in Section 16.
""")

# =====================================================================
md(r"""
## 11. Model training
* Loss = mean squared error between input window and reconstruction. Adam (lr 3e‑3, halved when the training
  loss stops improving), batch 128, **150 epochs** (fixed, the validation loss had flattened by then in the
  experiment above).
* **Step A — 5‑fold cross‑validation** over the 48 development participants. For each fold a fresh model is
  trained on the other 4 folds; the held‑out fold is scored (float model **and** its INT8 version). This gives
  “never‑seen‑person” errors for all 48 people → used for the threshold in Section 12.
* **Step B — final model** trained on all 48 development participants. This is the model that is evaluated
  on the test set and deployed.
""")
code(r"""
cv_hist, fold_rows, t_cv = [], [], time.time()
for k in range(N_FOLDS):
    Xtr_k = stack(lambda r: r['split'] == 'dev' and r['fold'] != k)
    Xva_k = stack(lambda r: r['split'] == 'dev' and r['fold'] == k)
    tf.keras.utils.set_random_seed(SEED + k)
    m = build_model()
    h, sec = fit(m, Xtr_k, Xva_k)
    runner8 = TFLiteRunner(to_tflite(m, representative(Xtr_k)))
    for r in dev_recs:
        if r['fold'] == k:
            r['oof_err'] = recon_error(m, r['win'])
            r['oof_err8'] = runner8.error(r['win'])
    cv_hist.append(h)
    fold_rows.append(dict(fold=k, train_mse=h['loss'][-1], val_mse=h['val_loss'][-1], seconds=sec))
    print(f'fold {k}: train MSE {h["loss"][-1]:.4f} | held-out MSE {h["val_loss"][-1]:.4f} | {sec:.0f}s')
fold_df = pd.DataFrame(fold_rows)
print(f'cross-validation: held-out MSE {fold_df.val_mse.mean():.4f} ± {fold_df.val_mse.std():.4f} '
      f'(train {fold_df.train_mse.mean():.4f}) | total {time.time() - t_cv:.0f}s')

tf.keras.utils.set_random_seed(SEED)
model = build_model()
H, train_sec = fit(model, X_dev)
print(f'\nfinal model: {EPOCHS} epochs on {len(X_dev)} windows of 48 participants, {train_sec:.1f}s, '
      f'final training MSE {H["loss"][-1]:.4f}')
model.save(os.path.join(MODELS, 'emg_autoencoder.keras'))
print('saved -> outputs/models/emg_autoencoder.keras')
RESULTS['training'] = dict(epochs=EPOCHS, lr=LR, batch=BATCH, final_train_seconds=round(train_sec, 1),
                           final_train_mse=round(H['loss'][-1], 5),
                           cv_heldout_mse_mean=round(fold_df.val_mse.mean(), 5), cv_heldout_mse_std=round(fold_df.val_mse.std(), 5),
                           cv_train_mse_mean=round(fold_df.train_mse.mean(), 5))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for k, h in enumerate(cv_hist):
    axes[0].plot(h['loss'], c=f'C{k}', lw=1, label=f'fold {k} train')
    axes[0].plot(h['val_loss'], c=f'C{k}', lw=1, ls='--', label=f'fold {k} held-out')
axes[0].set_yscale('log'); axes[0].set_xlabel('epoch'); axes[0].set_ylabel('MSE')
axes[0].set_title('5-fold CV: training (solid) vs unseen participants (dashed)'); axes[0].legend(fontsize=7, ncol=2)
axes[1].plot(H['loss'], c='k'); axes[1].set_yscale('log'); axes[1].set_xlabel('epoch')
axes[1].set_title('final model (all 48 development participants)')
plt.tight_layout(); savefig('05_training_loss.png')
""")
md(r"""
The held‑out (dashed) curves flatten and do not rise again, i.e. there is no strong over‑fitting at 150
epochs. The gap between training and held‑out loss is the cost of generalising to **new people**.
""")

# =====================================================================
md(r"""
## 12. Model evaluation on healthy recordings

### Threshold rule (fixed before looking at the test set)
`THRESHOLD = 99th percentile of the cross‑validated (out‑of‑fold) reconstruction errors of all 48
development participants.` By construction ~1 % of healthy development windows are above it. The INT8
threshold is computed the same way from the INT8 versions of the fold models.

The **test participants** then show how well this false‑positive rate (FPR) holds for completely new people.
""")
code(r"""
oof = np.concatenate([r['oof_err'] for r in dev_recs]); oof8 = np.concatenate([r['oof_err8'] for r in dev_recs])
THRESHOLD_PCT = 99.0
THRESHOLD = float(np.percentile(oof, THRESHOLD_PCT))
THRESHOLD_INT8 = float(np.percentile(oof8, THRESHOLD_PCT))
for r in recs:
    r['err'] = recon_error(model, r['win'])
err_test = np.concatenate([r['err'] for r in test_recs])
err_dev_fit = np.concatenate([r['err'] for r in dev_recs])
print(f'THRESHOLD (float) = {THRESHOLD:.4f} | THRESHOLD_INT8 = {THRESHOLD_INT8:.4f}')
print(f'dev, cross-validated (unseen persons): median {np.median(oof):.4f} | FPR {np.mean(oof > THRESHOLD) * 100:.2f}%')
print(f'dev, final model (seen in training)  : median {np.median(err_dev_fit):.4f} | FPR {np.mean(err_dev_fit > THRESHOLD) * 100:.2f}%')
print(f'TEST (9 new participants)            : median {np.median(err_test):.4f} | FPR {np.mean(err_test > THRESHOLD) * 100:.2f}%')
per_fold_fpr = {k: round(float(np.mean(np.concatenate([r['oof_err'] for r in dev_recs if r['fold'] == k]) > THRESHOLD) * 100), 2)
                for k in range(N_FOLDS)}
print('FPR per cross-validation fold (%):', per_fold_fpr)
RESULTS['threshold'] = dict(rule='99th percentile of 5-fold out-of-fold errors, 48 dev participants',
                            float=THRESHOLD, int8=THRESHOLD_INT8)
RESULTS['healthy_fpr_pct'] = dict(dev_cross_validated=round(float(np.mean(oof > THRESHOLD) * 100), 2),
                                  test=round(float(np.mean(err_test > THRESHOLD) * 100), 2), per_fold=per_fold_fpr)

plt.figure(figsize=(9, 4))
rng_ = (0, np.percentile(oof, 99.8))
plt.hist(oof, bins=100, range=rng_, density=True, histtype='step', lw=1.5, label='dev (cross-validated, unseen)')
plt.hist(err_test, bins=100, range=rng_, density=True, histtype='step', lw=1.5, label='test (unseen)')
plt.hist(err_dev_fit, bins=100, range=rng_, density=True, histtype='step', lw=1, ls=':', label='dev (final model, seen)')
plt.axvline(THRESHOLD, c='r', ls='--', label='threshold'); plt.xlabel('reconstruction error (MSE)')
plt.ylabel('density'); plt.legend(); plt.title('Reconstruction error distribution — healthy windows')
savefig('06_error_distribution.png')
""")
code(r"""
# ---- across participants and speeds: 48 cross-validated dev participants + 9 test participants ----
rows = [dict(subject=r['subject'], speed=r['speed'], set='dev (CV)', errs=r['oof_err']) for r in dev_recs] + \
       [dict(subject=r['subject'], speed=r['speed'], set='test', errs=r['err']) for r in test_recs]
per = pd.DataFrame([dict(subject=d['subject'], speed=d['speed'], set=d['set'], n_windows=len(d['errs']),
                         median_err=np.median(d['errs']), fp_windows=int(np.sum(d['errs'] > THRESHOLD))) for d in rows])
per.to_csv(os.path.join(OUT, 'per_recording_errors.csv'), index=False)
subj_fpr = per.groupby(['set', 'subject']).apply(lambda d: d.fp_windows.sum() / d.n_windows.sum() * 100,
                                                  include_groups=False).rename('fpr').reset_index()
speed_tbl = per.groupby(['set', 'speed']).apply(lambda d: pd.Series(dict(
    median_err=np.median(np.concatenate([x['errs'] for x in rows if x['set'] == d.name[0] and x['speed'] == d.name[1]])),
    fpr_pct=d.fp_windows.sum() / d.n_windows.sum() * 100)), include_groups=False).round(3)
print('by speed:\n', speed_tbl)
print('\nper-participant FPR (%) — dev (CV): median {:.1f}, 90th pct {:.1f}, max {:.1f}'.format(
      *np.percentile(subj_fpr[subj_fpr.set == 'dev (CV)'].fpr, [50, 90, 100])))
print('per-participant FPR (%) — test:', {f'S{int(s)}': round(v, 1) for s, v in subj_fpr[subj_fpr.set == 'test'][['subject', 'fpr']].values})
RESULTS['by_speed'] = {f'{a}|{b}': v for (a, b), v in speed_tbl.to_dict(orient='index').items()}
RESULTS['test_fpr_by_participant_pct'] = {f'S{int(s)}': round(float(v), 2) for s, v in subj_fpr[subj_fpr.set == 'test'][['subject', 'fpr']].values}

fig, axes = plt.subplots(1, 2, figsize=(15, 4), gridspec_kw=dict(width_ratios=[2.2, 1]))
sf = subj_fpr.sort_values('fpr')
axes[0].bar(range(len(sf)), sf.fpr, color=['tab:orange' if s == 'test' else 'tab:blue' for s in sf.set])
axes[0].set_xticks(range(len(sf))); axes[0].set_xticklabels([f'S{int(s)}' for s in sf.subject], rotation=90, fontsize=7)
axes[0].axhline(1, c='r', ls='--', lw=1); axes[0].set_ylabel('% windows above threshold')
axes[0].set_title('Healthy false-positive rate per participant (blue = dev cross-validated, orange = test)')
spds = (0.5, 0.75, 1.0)
data = [np.concatenate([x['errs'] for x in rows if x['speed'] == v]) for v in spds]
axes[1].boxplot(data, showfliers=False)
axes[1].set_xticks(range(1, len(spds) + 1), [f'{v} m/s' for v in spds])
axes[1].axhline(THRESHOLD, c='r', ls='--'); axes[1].set_title('error per speed (all unseen participants)')
plt.tight_layout(); savefig('07_error_by_participant_and_speed.png')
""")
code(r"""
# what does a reconstruction look like? (median-error and high-error test windows)
order = np.argsort(err_test)
fig, axes = plt.subplots(2, 3, figsize=(14, 5), sharex=True)
for row, (idx, lab) in enumerate(((order[len(order) // 2], 'typical (median error)'),
                                  (order[int(len(order) * 0.995)], 'one of the worst 0.5%'))):
    x = X_test[idx]; xr = model.predict(x[None], verbose=0)[0]
    for c in range(3):
        axes[row, c].plot(x[:, c], label='input'); axes[row, c].plot(xr[:, c], '--', label='reconstruction')
        axes[row, c].set_title(f'{CH_NAMES[c]} — {lab}', fontsize=9)
axes[0, 0].legend(); axes[0, 0].set_ylabel('ln(MAV/cal)'); axes[1, 0].set_ylabel('ln(MAV/cal)')
plt.tight_layout(); savefig('08_reconstruction_examples.png')

for r in recs:   # quality-excluded recordings: NOT labelled abnormal, shown only for interest
    if r['excluded']:
        print(f"excluded S{r['subject']} @ {r['speed']} m/s: median error {np.median(r['err']):.4f}, "
              f"{np.mean(r['err'] > THRESHOLD) * 100:.1f}% windows above threshold")
""")
md(r"""
**How to read these results:** the cross‑validated FPR is ~1 % by construction; the **test FPR** is the
honest estimate of how often a *new healthy person* walking normally triggers an “Anomalous” window.
False alarms are not spread evenly: most participants have almost none, a few have many — healthy gait is
individual, and 48 training people cannot cover every walking style. On the device, requiring several
consecutive anomalous windows (e.g. 3 of the last 4) before raising an alarm would remove most isolated
false alarms, and a per‑user threshold (from a longer calibration walk) would help the few “unusual but
healthy” walkers.

The quality‑excluded S53 recordings are shown only out of interest; we do **not** know whether they reflect
an electrode problem or real behaviour, so they are not used as “abnormal” examples.
""")

# =====================================================================
md(r"""
## 13. Anomaly detection demonstration — **SYNTHETIC perturbations**
> ⚠️ These are **artificial modifications of healthy signals**, not recordings of patients.
> They test whether the detector reacts to the *types* of change we care about. They say nothing about
> sensitivity for real conditions such as foot drop, stroke or Parkinson’s gait.

Procedure, mimicking the device: for each **test** recording the first 20 s (calibration) are left untouched;
the perturbation is applied to the MAV signal **after** calibration; then the same normalisation and windowing
are applied and only windows fully after the calibration period are scored. The same windows without
perturbation are the “clean” reference. Perturbations were defined in Section 10:

| perturbation | what it simulates (mechanistically) |
|---|---|
| amplitude ×1.5 / ×2 / ×0.67 (all channels) | generally stronger / weaker muscle activation |
| R‑TA ×0.5 / ×0.25 | weaker right foot lifting |
| multiplicative noise σ = 0.3 / 0.6 | more variable, irregular activation |
| R‑GM shifted by 0.3 s / 0.6 s | push‑off activation at the wrong time in the gait cycle |
| R‑TA bursts smoothed (2 s moving average) | loss of the phasic on/off pattern of the right TA |
| L/R imbalance: R‑TA ×1.5, L‑TA ×0.6 | changed relative activation between legs |
""")
code(r"""
demo_df, demo_errs, n_scored = perturbation_eval(test_recs, lambda X: recon_error(model, X), THRESHOLD)
demo_df.to_csv(os.path.join(OUT, 'synthetic_anomaly_results_float.csv'), index=False)
print('SYNTHETIC perturbation test on held-out TEST participants (float Keras model)')
print(f'scored windows per condition: {n_scored}')
print(demo_df.round(3).to_string(index=False))
RESULTS['synthetic_demo_float'] = demo_df.round(4).to_dict(orient='records')
""")
md(r"""
### Operating points — the false‑alarm vs. sensitivity trade‑off
The deployed threshold (99th percentile) was fixed *before* testing. To show what a less conservative choice
would cost, the table below evaluates the **same model** at thresholds taken from the 95th and 97.5th
percentiles of the same cross‑validated healthy errors. This is for discussion only — the deployed threshold is
not changed based on these test results.
""")
code(r"""
op_rows = []
for pct in (95.0, 97.5, 99.0):
    thr = float(np.percentile(oof, pct))
    row = dict(threshold_percentile=pct, threshold=round(thr, 4),
               **{name: round(float(np.mean(e > thr) * 100), 1) for name, e in demo_errs.items()})
    op_rows.append(row)
op_df = pd.DataFrame(op_rows).rename(columns={'clean': 'clean healthy (= FPR)'})
op_df.to_csv(os.path.join(OUT, 'operating_points_test.csv'), index=False)
print('% of TEST windows flagged at different thresholds (SYNTHETIC perturbations):')
print(op_df.set_index('threshold_percentile').T.to_string())
RESULTS['operating_points_test'] = op_df.to_dict(orient='records')
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw=dict(width_ratios=[1.3, 1]))
d = demo_df.iloc[::-1]
axes[0].barh(d.perturbation, d.flagged_pct, color=['tab:green' if p.startswith('none') else 'tab:orange' for p in d.perturbation])
for y, v in enumerate(d.flagged_pct):
    axes[0].text(v + 1, y, f'{v:.1f}%', va='center', fontsize=8)
axes[0].set_xlabel('% windows flagged as anomalous'); axes[0].set_xlim(0, 110)
axes[0].set_title('SYNTHETIC perturbations — detection rate (test participants)')
names = ['clean', 'amplitude x1.5 (all)', 'amplitude x0.67 (all)', 'noise sigma 0.3', 'R-GM shifted 0.3 s', 'R-TA x0.5', 'R-TA bursts smoothed']
axes[1].boxplot([demo_errs[n] for n in names], showfliers=False)
axes[1].set_xticks(range(1, len(names) + 1), [n.replace(' (all)', '') for n in names])
axes[1].axhline(THRESHOLD, c='r', ls='--', label='threshold'); axes[1].set_yscale('log')
axes[1].tick_params(axis='x', rotation=30); axes[1].legend(); axes[1].set_title('error: clean vs. perturbed')
plt.tight_layout(); savefig('09_synthetic_anomaly_detection.png')

# one example: same test recording, clean vs perturbed, with the per-window decision
r = test_recs[0]; fn = PERTURBATIONS['noise sigma 0.6']
xp = r['x'].copy(); xp[CAL_SAMPLES:] = fn(xp[CAL_SAMPLES:], np.random.default_rng(0))
xpn = normalise(xp, r['cal_mean'])
wc, st = make_windows(r['xn']); wp, _ = make_windows(xpn)
ec, ep = recon_error(model, wc), recon_error(model, wp)
tt = np.arange(len(r['xn'])) / FS; tw = (st + WINDOW) / FS
fig, ax = plt.subplots(3, 1, figsize=(13, 7), sharex=True)
ax[0].plot(tt, r['xn']); ax[0].set_title(f'S{r["subject"]} @ {r["speed"]} m/s — clean (normalised)')
ax[1].plot(tt, xpn); ax[1].set_title('SYNTHETIC: multiplicative noise σ=0.6 added after calibration')
ax[1].legend(CH_NAMES, ncol=3, fontsize=8)
for a in ax:
    a.axvspan(0, CAL_SECONDS, color='gray', alpha=.15)
ax[2].plot(tw, ec, '.-', label='clean'); ax[2].plot(tw, ep, '.-', label='perturbed')
ax[2].axhline(THRESHOLD, c='r', ls='--', label='threshold')
ax[2].set_ylabel('error'); ax[2].set_xlabel('time (s) at window end — grey = calibration period'); ax[2].legend(ncol=3)
plt.tight_layout(); savefig('10_synthetic_example_timeline.png')
""")
md(r"""
**Interpretation (numbers in the tables above):**
* **AUC** answers “are perturbed windows *scored* higher than clean ones?”. It is high (≈ 0.8–1.0) for
  amplitude changes in either direction, stronger irregularity and left/right imbalance — the model clearly
  separates them from healthy walking.
* **% flagged** answers “how often does the fixed threshold fire?”. Because a few unusual‑but‑healthy
  development participants push the 99th‑percentile threshold up, the deployed detector is **conservative**:
  very few false alarms, but only the strongest perturbations (×2 amplitude, strong noise) exceed it in a large
  share of windows. Lower thresholds (operating‑point table) flag more — at the price of more false alarms.
  A per‑user threshold learnt during calibration would likely improve this trade‑off (future work).
* Small timing shifts of the calf muscle are only weakly separated (AUC ≈ 0.65): such shifts lie inside the
  range of normal healthy variability the model has learned to accept.
* Loss of the R‑TA burst pattern (smoothing) is **not** detected — a smooth signal is easy to rebuild.
  A dedicated feature (e.g. per‑channel peak‑to‑trough ratio compared with calibration) would be needed.
* None of this measures performance on real pathological gait.
""")

# =====================================================================
md(r"""
## 14. TensorFlow Lite conversion (float32)
First a plain float32 `.tflite` file with a fixed input shape `[1, 32, 3]` — useful as a reference and to
check that conversion does not change the outputs.
""")
code(r"""
tflite_float = to_tflite(model)
FLOAT_PATH = os.path.join(MODELS, 'emg_autoencoder_float32.tflite')
open(FLOAT_PATH, 'wb').write(tflite_float)
float_runner = TFLiteRunner(tflite_float)
diff = np.abs(float_runner.predict(X_test[:500]) - model.predict(X_test[:500], verbose=0)).max()
print(f'float32 TFLite size: {len(tflite_float)} bytes | input {list(float_runner.inp["shape"])} | '
      f'max |TFLite - Keras| on 500 test windows: {diff:.2e}')
""")

# =====================================================================
md(r"""
## 15. INT8 quantization (full integer)
Full‑integer quantization stores weights **and** activations as 8‑bit integers, with `int8` input and output
tensors. The ESP32‑C6 (RISC‑V `rv32imac`) has **no floating‑point unit**, so integer inference is the right
choice for speed. A **representative dataset** (1 000 random *development* windows) tells the converter the
value ranges. We then compare float vs. INT8 errors and decisions on the test participants.
""")
code(r"""
tflite_int8 = to_tflite(model, representative(X_dev))
INT8_PATH = os.path.join(MODELS, 'emg_autoencoder_int8.tflite')
open(INT8_PATH, 'wb').write(tflite_int8)
int8_runner = TFLiteRunner(tflite_int8)
IN_SCALE, IN_ZP = int8_runner.inp['quantization']; OUT_SCALE, OUT_ZP = int8_runner.out['quantization']
print(f'int8 model: {len(tflite_int8)} bytes')
print(f'input : {int8_runner.inp["dtype"].__name__} {list(int8_runner.inp["shape"])} scale={IN_SCALE:.6f} zero_point={IN_ZP}')
print(f'output: {int8_runner.out["dtype"].__name__} {list(int8_runner.out["shape"])} scale={OUT_SCALE:.6f} zero_point={OUT_ZP}')
lo_q, hi_q = (-128 - IN_ZP) * IN_SCALE, (127 - IN_ZP) * IN_SCALE
print(f'representable input range: [{lo_q:.3f}, {hi_q:.3f}] '
      f'(possible normalised range: [{np.log(RATIO_MIN):.3f}, {np.log(RATIO_MAX):.3f}])')
print(f'test input values outside the int8 range (get saturated): {np.mean((X_test < lo_q) | (X_test > hi_q)) * 100:.3f}%')
""")
code(r"""
e8_test = int8_runner.error(X_test)
cmp = pd.DataFrame([
    dict(metric='median test error', float32=np.median(err_test), int8=np.median(e8_test)),
    dict(metric='threshold (99th pct, CV out-of-fold)', float32=THRESHOLD, int8=THRESHOLD_INT8),
    dict(metric='test FPR % (own threshold)', float32=np.mean(err_test > THRESHOLD) * 100,
         int8=np.mean(e8_test > THRESHOLD_INT8) * 100),
    dict(metric='test FPR % (int8 model, float threshold)', float32=np.nan, int8=np.mean(e8_test > THRESHOLD) * 100),
])
corr = np.corrcoef(err_test, e8_test)[0, 1]
agree = np.mean((err_test > THRESHOLD) == (e8_test > THRESHOLD_INT8)) * 100
print(cmp.round(4).to_string(index=False))
print(f'\ncorrelation float vs int8 window errors: {corr:.4f} | identical Normal/Anomalous decisions: {agree:.2f}%')

demo8, _, _ = perturbation_eval(test_recs, int8_runner.error, THRESHOLD_INT8)
both = demo_df[['perturbation', 'flagged_pct', 'roc_auc']].rename(columns={'flagged_pct': 'float32_flagged_%', 'roc_auc': 'float32_auc'})
both['int8_flagged_%'] = demo8.flagged_pct.values
both['int8_auc'] = demo8.roc_auc.values
print('\nSYNTHETIC perturbations — float32 vs int8 (each with its own threshold), test participants:')
print(both.round(3).to_string(index=False))
both.to_csv(os.path.join(OUT, 'quantization_comparison_synthetic.csv'), index=False)

plt.figure(figsize=(5, 5))
plt.scatter(err_test, e8_test, s=3, alpha=.3)
lim = np.percentile(err_test, 99.9); plt.plot([0, lim], [0, lim], 'k--', lw=1)
plt.axvline(THRESHOLD, c='r', ls=':'); plt.axhline(THRESHOLD_INT8, c='r', ls=':')
plt.xlim(0, lim); plt.ylim(0, lim); plt.xlabel('float32 error'); plt.ylabel('int8 error')
plt.title('Reconstruction error: float32 vs INT8 (test windows)'); savefig('11_quantization_error_scatter.png')
RESULTS['quantization'] = dict(int8_threshold=THRESHOLD_INT8, error_correlation=round(float(corr), 5),
                               decision_agreement_pct=round(float(agree), 2),
                               test_fpr_int8_pct=round(float(np.mean(e8_test > THRESHOLD_INT8) * 100), 2),
                               input_scale=float(IN_SCALE), input_zero_point=int(IN_ZP),
                               output_scale=float(OUT_SCALE), output_zero_point=int(OUT_ZP),
                               synthetic=both.round(3).to_dict(orient='records'))
""")
md(r"""
**Threshold after quantization:** INT8 rounding adds a little reconstruction error. Instead of re‑using the
float threshold we use `THRESHOLD_INT8`, computed with the **INT8 versions of the cross‑validation models**
on unseen participants — exactly the same rule as the float threshold, applied to the deployed number format.
""")

# =====================================================================
md(r"""
## 16. Model size, TFLite‑Micro compatibility and deployment files
""")
code(r"""
# _get_ops_details() is an internal (underscore) interpreter method, present in both tf.lite and LiteRT
ops = sorted({d['op_name'] for d in int8_runner.it._get_ops_details()})
TFLM_BUILTINS = {'FULLY_CONNECTED', 'RESHAPE', 'QUANTIZE', 'DEQUANTIZE', 'CONV_2D', 'DEPTHWISE_CONV_2D',
                 'TRANSPOSE_CONV', 'RELU', 'ADD', 'MUL', 'SOFTMAX', 'LOGISTIC', 'MAX_POOL_2D', 'AVERAGE_POOL_2D',
                 'EXPAND_DIMS', 'SQUEEZE', 'STRIDED_SLICE', 'CONCATENATION', 'SHAPE', 'PACK'}
print('ops in INT8 model:', ops)
print('all ops are TFLite-Micro builtins:', set(ops) <= TFLM_BUILTINS)
assert set(ops) <= TFLM_BUILTINS
print('input/output tensors int8:', int8_runner.inp['dtype'] == np.int8 and int8_runner.out['dtype'] == np.int8)

def layer_macs(l):
    i, o = l.input.shape, l.output.shape
    if isinstance(l, tf.keras.layers.Dense):
        return i[-1] * o[-1]
    if isinstance(l, tf.keras.layers.Conv1DTranspose):
        return i[1] * l.kernel_size[0] * i[-1] * l.filters
    if isinstance(l, tf.keras.layers.Conv1D):
        return o[1] * l.kernel_size[0] * i[-1] * l.filters
    return 0
macs = int(sum(layer_macs(l) for l in model.layers[1:]))
act_peak = int(max(np.prod(l.input.shape[1:]) + np.prod(l.output.shape[1:]) for l in model.layers[1:]))  # int8 bytes
size = pd.DataFrame([
    ('parameters', f'{model.count_params():,}'),
    ('Keras model file', f'{os.path.getsize(os.path.join(MODELS, "emg_autoencoder.keras")) / 1024:.1f} KB'),
    ('float32 .tflite', f'{len(tflite_float) / 1024:.1f} KB'),
    ('INT8 .tflite (flash)', f'{len(tflite_int8) / 1024:.1f} KB'),
    ('size reduction float32 -> INT8', f'{len(tflite_float) / len(tflite_int8):.1f}x'),
    ('multiply-accumulates per inference', f'{macs:,}'),
    ('peak activation memory (estimate)', f'~{act_peak} bytes  (tensor arena reserved: 8 KB)'),
], columns=['item', 'value'])
print(size.to_string(index=False))
RESULTS['size'] = dict(params=int(model.count_params()), tflite_float_bytes=len(tflite_float),
                       tflite_int8_bytes=len(tflite_int8), macs=int(macs), ops=ops)
""")
md(r"""
**ESP32‑C6 budget:** 512 KB HP SRAM; 4 MB flash on the NPG Lite (some pages state 8 MB).
The INT8 model needs only tens of KB of flash and a few KB of RAM — a few percent of the chip. At the number of
multiply‑accumulates printed above per window and one window every 0.5 s, compute is not a concern for a 160 MHz core
(expected well below 10 ms per inference, but this **must be measured on the hardware**; the firmware
template prints the time). The exact tensor‑arena size must also be read on the device with
`interpreter.arena_used_bytes()`.

Below we export the C/C++ files for the firmware (`firmware/esp32_emg_anomaly/` in the project contains
an Arduino sketch template that uses them).
""")
code(r"""
def to_c_array(data, name):
    lines = [', '.join(f'0x{b:02x}' for b in data[i:i + 12]) for i in range(0, len(data), 12)]
    return (f'// Auto-generated from emg_autoencoder_int8.tflite - do not edit by hand\n'
            f'#pragma once\n#include <cstdint>\n\n'
            f'alignas(16) const unsigned char {name}[] = {{\n  ' + ',\n  '.join(lines) + '\n};\n'
            f'const unsigned int {name}_len = {len(data)};\n')
open(os.path.join(DEPLOY, 'emg_model_data.h'), 'w').write(to_c_array(tflite_int8, 'g_emg_model'))

b_hp, a_hp = biquad_highpass_coeffs(HP_CUTOFF, DEVICE_FS)
params_h = f'''// Auto-generated by the training notebook. All values come from the executed notebook.
#pragma once

// ---- acquisition / MAV feature extraction (must match notebook section 7.4) ----
#define EMG_NUM_CHANNELS   3          // CH1 R-TA, CH2 R-GM, CH3 L-TA
#define EMG_DEVICE_FS_HZ   {DEVICE_FS:.1f}f
#define EMG_MAV_BLOCK      {MAV_BLOCK}           // raw samples averaged per MAV value (62 ms)
#define EMG_MAV_FS_HZ      {DEVICE_FS / MAV_BLOCK:.4f}f   // dataset: {FS:.4f} Hz
static const float EMG_HP_B[3] = {{{b_hp[0]:.9f}f, {b_hp[1]:.9f}f, {b_hp[2]:.9f}f}};   // 2nd-order high-pass {HP_CUTOFF:.0f} Hz
static const float EMG_HP_A[3] = {{1.0f, {a_hp[1]:.9f}f, {a_hp[2]:.9f}f}};

// ---- normalisation: x = ln(clip(mav / cal_mean, RATIO_MIN, RATIO_MAX)) ----
#define EMG_CAL_SECONDS    {CAL_SECONDS:.1f}f
#define EMG_CAL_SAMPLES    {int(round(CAL_SECONDS * DEVICE_FS / MAV_BLOCK))}         // MAV samples in the calibration walk
#define EMG_RATIO_MIN      {RATIO_MIN}f
#define EMG_RATIO_MAX      {RATIO_MAX}f

// ---- windowing ----
#define EMG_WINDOW         {WINDOW}          // MAV samples per window (~{WINDOW / FS:.2f} s)
#define EMG_STEP           {STEP}           // new inference every STEP MAV samples ({100 * (1 - STEP / WINDOW):.0f}% overlap)

// ---- INT8 model I/O quantisation ----
#define EMG_IN_SCALE       {IN_SCALE:.9f}f
#define EMG_IN_ZERO_POINT  {IN_ZP}
#define EMG_OUT_SCALE      {OUT_SCALE:.9f}f
#define EMG_OUT_ZERO_POINT {OUT_ZP}

// ---- anomaly decision ----
// reconstruction error = mean over 32x3 of (dequantised_input - dequantised_output)^2
#define EMG_THRESHOLD      {THRESHOLD_INT8:.6f}f   // 99th pct of cross-validated INT8 errors
#define EMG_THRESHOLD_FLOAT_MODEL {THRESHOLD:.6f}f  // (reference only)
#define EMG_TENSOR_ARENA   (8 * 1024)
'''
open(os.path.join(DEPLOY, 'emg_model_params.h'), 'w').write(params_h)

deploy_spec = dict(
    model_file='emg_autoencoder_int8.tflite', ops=ops,
    input=dict(name='emg_window', dtype='int8', shape=[1, WINDOW, 3], channel_order=CH_NAMES,
               scale=float(IN_SCALE), zero_point=int(IN_ZP),
               meaning=f'ln(clip(MAV / calibration_mean, {RATIO_MIN}, {RATIO_MAX})), oldest sample first'),
    output=dict(dtype='int8', shape=[1, WINDOW, 3], scale=float(OUT_SCALE), zero_point=int(OUT_ZP),
                meaning='reconstruction of the input window'),
    preprocessing=dict(device_fs_hz=DEVICE_FS, highpass_hz=HP_CUTOFF, mav_block=MAV_BLOCK,
                       mav_fs_hz=DEVICE_FS / MAV_BLOCK, dataset_fs_hz=FS, calibration_seconds=CAL_SECONDS,
                       ratio_min=RATIO_MIN, ratio_max=RATIO_MAX, window=WINDOW, step=STEP),
    decision=dict(error='mean squared error over the 96 dequantised values', threshold_int8_model=THRESHOLD_INT8,
                  threshold_float_model=THRESHOLD, rule='error > threshold -> Anomalous'),
)
json.dump(deploy_spec, open(os.path.join(DEPLOY, 'deployment_spec.json'), 'w'), indent=2)
shutil.copy(INT8_PATH, DEPLOY)

# reference test vector so the firmware can be checked against Python
idx = int(np.argsort(e8_test)[len(e8_test) // 2])
xq = np.clip(np.round(X_test[idx] / IN_SCALE + IN_ZP), -128, 127).astype(np.int8)
xdq = (xq.astype(np.float32) - IN_ZP) * IN_SCALE
expected = float(int8_runner.error(xdq[None])[0])     # what the MCU computes from the quantised window
tv = ('// One real test window (quantised) and its expected INT8-model error, for firmware self-test\n#pragma once\n#include <cstdint>\n'
      f'const int8_t g_test_window[{WINDOW * 3}] = {{{", ".join(map(str, xq.flatten()))}}};\n'
      f'const float g_test_expected_error = {expected:.6f}f;\n')
open(os.path.join(DEPLOY, 'emg_test_vector.h'), 'w').write(tv)
print('deployment files:', sorted(os.listdir(DEPLOY)))
print(params_h)
""")

# =====================================================================
md(r"""
## 17. Final results and conclusion
""")
code(r"""
json.dump(RESULTS, open(os.path.join(OUT, 'results.json'), 'w'), indent=2, default=float)
R = RESULTS
summary = pd.DataFrame([
    ('Dataset', f"{R['dataset']['n_files']} EMG recordings, {R['dataset']['n_participants']} healthy participants, 3 speeds"),
    ('Sampling frequency (verified)', f"{R['dataset']['sampling_hz']} Hz MAV (dt = {R['dataset']['sample_interval_s'] * 1000:.1f} ms)"),
    ('Channels', ', '.join(f'{k} = {v.split(":")[0]}' for k, v in R['channel_mapping'].items())),
    ('Excluded by quality rule', ', '.join(R['excluded_recordings'])),
    ('Normalisation', 'ln(MAV / mean of first 20 s), per recording & channel'),
    ('Window', f"{R['windowing']['window_samples']} samples ({R['windowing']['window_s']} s), "
               f"{R['windowing']['overlap_pct']:.0f}% overlap, {R['windowing']['total_windows']} windows"),
    ('Split (participants)', f"dev {len(R['split']['dev'])} (5-fold CV) / test {len(R['split']['test'])}"),
    ('Model', f"{R['model']['layers']} - {R['model']['params']:,} params"),
    ('Training', f"{R['training']['epochs']} epochs, final model {R['training']['final_train_seconds']} s; "
                 f"CV held-out MSE {R['training']['cv_heldout_mse_mean']:.4f} ± {R['training']['cv_heldout_mse_std']:.4f} "
                 f"(train {R['training']['cv_train_mse_mean']:.4f})"),
    ('Threshold (float / int8)', f"{R['threshold']['float']:.4f} / {R['threshold']['int8']:.4f}"),
    ('Healthy FPR, test participants (float / int8)', f"{R['healthy_fpr_pct']['test']}% / {R['quantization']['test_fpr_int8_pct']}% of windows"),
    ('INT8 model size', f"{R['size']['tflite_int8_bytes'] / 1024:.1f} KB (float32: {R['size']['tflite_float_bytes'] / 1024:.1f} KB)"),
    ('float vs int8 decision agreement', f"{R['quantization']['decision_agreement_pct']}%"),
    ('TFLite-Micro ops', ', '.join(R['size']['ops'])),
], columns=['item', 'result'])
pd.set_option('display.max_colwidth', 200)
print(summary.to_string(index=False))
summary.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
print('\nSYNTHETIC perturbation detection (INT8 model, test participants):')
print(both[['perturbation', 'int8_flagged_%', 'int8_auc']].round(2).to_string(index=False))
""")
md(r"""
### Conclusion
* We verified the dataset structure, channel mapping and sampling rate directly from the files, cleaned the
  data, and built a participant‑independent, leakage‑free pipeline (test participants never used for any
  decision; threshold from 5‑fold cross‑validation).
* A very small autoencoder (selected on validation data; parameter count in the table above) learns healthy
  3‑muscle activation patterns. Its INT8 version is only a few tens of KB, uses only TFLite‑Micro builtin ops, and gives practically the same decisions as the float model.
* On **synthetic** perturbations, amplitude changes (up or down), stronger variability and left/right imbalance
  are clearly *separated* from healthy windows (high AUC). With the conservative deployed threshold, however,
  only the strongest perturbations trigger a large share of windows; small timing shifts are weakly separated
  and loss of the burst pattern is not detected.

### Limitations (please mention these in the presentation)
1. **Conservative threshold** — a population‑level 99th‑percentile threshold gives very few false alarms on
   new healthy people but low per‑window sensitivity to moderate synthetic changes (see operating points).
1. **No real abnormal‑gait data** — all “anomaly” results are synthetic; no clinical sensitivity/specificity can
   be claimed.
2. **Healthy false alarms are uneven** — a few healthy participants trigger many more alarms than the 1 %
   target (Section 12).
3. **Sensor mismatch** — training data are Delsys MAV; the NPG Lite samples raw EMG at 500 Hz. Our on‑device
   MAV + calibration normalisation is designed to bridge this, but it is **not yet validated** with real NPG
   recordings.
4. **Treadmill only, fixed speeds, young healthy adults (24 ± 5 years)** — over‑ground walking, turns, stairs,
   older users or different footwear may raise false alarms.
5. **Calibration dependence** — a deviation already present during the 20 s calibration walk cannot be
   detected; electrode displacement after calibration will look like an anomaly.
6. **Reconstruction error is blind to “too smooth” signals** (loss of bursts).
7. Electrode placement must follow the SENIAM positions used in the dataset.

### Future improvements
* Record 5–10 healthy volunteers with the NPG Lite itself, compare the MAV shapes with the dataset, then
  fine‑tune and re‑threshold the model on device data.
* Collect (ethically approved) data of simulated gait deviations (e.g. ankle brace, deliberate foot slap) or
  clinical data to measure real detection performance.
* Add alarm smoothing (k‑of‑n windows), per‑user thresholds, a burst‑strength feature, and BLE output.
* Report per‑channel error contributions to tell the user *which* muscle deviates.
""")
code(r"""
# ---- save everything to Google Drive (Colab) and make a zip for download ----
zip_path = shutil.make_archive(os.path.join(BASE, 'emg_tinyml_outputs'), 'zip', OUT)
print('zip of all outputs:', os.path.relpath(zip_path, BASE), f'({os.path.getsize(zip_path) / 1e6:.1f} MB)')
SAVE_TO_DRIVE = True
if IN_COLAB and SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    dst = '/content/drive/MyDrive/EMG_TinyML_outputs'
    shutil.copytree(OUT, dst, dirs_exist_ok=True)
    print('copied outputs to Google Drive:', dst)
print('\noutput files:')
for root, _, files in os.walk(OUT):
    for f in sorted(files):
        p = os.path.join(root, f)
        print(f'  {os.path.relpath(p, BASE):60s} {os.path.getsize(p) / 1024:8.1f} KB')
""")

# =====================================================================
nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in C]
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
               "language_info": {"name": "python"},
               "colab": {"provenance": [], "toc_visible": True}}
out = Path(__file__).resolve().parent.parent / "EMG_Gait_Anomaly_TinyML.ipynb"
nbf.write(nb, out)
print("wrote", out, "with", len(nb.cells), "cells")
