"""Compare the board's MAV computation with the Python reference on the SAME raw samples.

Usage:  python tools/compare_capture.py <serial log containing CAPTURE_BEGIN ... CAPTURE_END>

At boot the firmware stores its first raw ADC samples and the MAV values it computed from
them, then prints both. This script re-computes MAV from those raw samples with the notebook's
raw_to_mav() formula (float64) and reports the difference.
"""
import re, sys
import numpy as np

B = [0.837087990, -1.674175980, 0.837087990]
A = [1.0, -1.647457618, 0.700894342]
BLOCK = 31

def raw_to_mav(raw):
    y = np.zeros_like(raw, dtype=np.float64); x1 = x2 = y1 = y2 = np.zeros(raw.shape[1])
    for n in range(len(raw)):
        x0 = raw[n].astype(np.float64)
        y0 = B[0] * x0 + B[1] * x1 + B[2] * x2 - A[1] * y1 - A[2] * y2
        x2, x1, y2, y1 = x1, x0, y1, y0
        y[n] = y0
    nb = len(y) // BLOCK
    return np.abs(y[:nb * BLOCK]).reshape(nb, BLOCK, -1).mean(axis=1)

txt = open(sys.argv[1], errors='replace').read()
m = re.search(r'CAPTURE_BEGIN,(\d+),(\d+)\r?\n(.*?)CAPTURE_END', txt, re.S)
if not m:
    sys.exit('no complete CAPTURE_BEGIN ... CAPTURE_END block in the log')
raw = np.array([[int(v) for v in l.split(',')[1:4]] for l in m.group(3).splitlines() if l.startswith('R,')])
dev = np.array([[float(v) for v in l.split(',')[1:4]] for l in m.group(3).splitlines() if l.startswith('M,')])
ref = raw_to_mav(raw)
n = min(len(dev), len(ref))
rel = np.abs(dev[:n] - ref[:n]) / np.maximum(np.abs(ref[:n]), 1e-6)
print(f'raw samples: {len(raw)} (expected {m.group(1)}) | device MAV blocks: {len(dev)} | Python MAV blocks: {len(ref)}')
for ch, name in enumerate(['CH1 R-TA', 'CH2 R-GM', 'CH3 L-TA']):
    r = raw[:, ch]
    print(f'  {name}: raw min {r.min()} max {r.max()} mean {r.mean():.1f} | device MAV mean {dev[:, ch].mean():.3f} '
          f'| Python MAV mean {ref[:, ch].mean():.3f}')
print(f'max relative difference device(float32) vs Python(float64): {rel.max():.2e}')
print('RESULT:', 'PASS' if n == len(ref) and rel.max() < 1e-3 else 'FAIL')
# simple spectrum check of the raw signal: share of 50 Hz mains interference
for ch, name in enumerate(['CH1', 'CH2', 'CH3']):
    x = raw[:, ch] - raw[:, ch].mean()
    f = np.fft.rfftfreq(len(x), 1 / 500.0); P = np.abs(np.fft.rfft(x)) ** 2
    band = (f > 20)
    hum = band & (np.abs(f - 50) < 2) | band & (np.abs(f - 100) < 2) | band & (np.abs(f - 150) < 2)
    print(f'  {name}: share of >20 Hz power at 50/100/150 Hz (mains): {P[hum].sum() / max(P[band].sum(), 1e-9):.0%}')
