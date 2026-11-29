"""Exports the code cells of EMG_Gait_Anomaly_TinyML.ipynb to emg_gait_tinyml.py (identical code).

Run from the project folder:  python scripts/export_script.py
Section headings become comments; bare expressions at the end of a cell are wrapped in print().
"""
import nbformat

nb = nbformat.read('EMG_Gait_Anomaly_TinyML.ipynb', 4)
out = ['"""EMG-Based Gait Anomaly Detection Using TinyML - clean script version.',
       'Generated from EMG_Gait_Anomaly_TinyML.ipynb by scripts/export_script.py (identical code).',
       'Run from the project folder:  python emg_gait_tinyml.py',
       'Figures are saved (not displayed) and all outputs are written to ./outputs/."""', '']
BARE_LAST_LINES = ('example.head()', "exp_df.set_index('config').T")
for c in nb.cells:
    if c.cell_type == 'markdown':
        heads = [l for l in c.source.splitlines() if l.startswith('#')]
        if heads:
            out += ['', '# ' + '=' * 70] + [f'# {h.lstrip("# ").strip()}' for h in heads[:2]] + ['# ' + '=' * 70]
    else:
        lines = c.source.splitlines()
        if lines and lines[-1].strip() in BARE_LAST_LINES:
            lines[-1] = f'print({lines[-1].strip()})'
        out += lines + ['']
open('emg_gait_tinyml.py', 'w').write('\n'.join(out))
print('wrote emg_gait_tinyml.py,', len(out), 'lines')
