# Simple examples of measures/PSD.py: Welch vs multitaper PSD and the
# dominant oscillation frequency f_peak, with known answers and a figure.
#
# Run from the repository root:
#   python tests/test_psd.py

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import Hz, second

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from measures.PSD import multitaper_psd, peak_frequency, psd

RUN_NETWORK = True          # set to False to skip the Brunel simulations

DT = 1e-3                   # s, sampling step of the example signals
T = 10.0                    # s, duration
t = np.arange(0, T, DT)
rng = np.random.default_rng(0)


# --- 1. White noise: flat PSD at 2 var dt, multitaper has less scatter ----

noise = 2 * rng.standard_normal(t.size)                  # variance 4
f_w, S_w = psd(noise, DT, segment_length=1.0)            # 1 Hz resolution
f_m, S_m = multitaper_psd(noise, DT, half_bandwidth=1.0)  # 2 Hz resolution
print(f"white noise level: Welch {S_w[1:-1].mean():.4f}, multitaper "
      f"{S_m[1:-1].mean():.4f} (expected {2 * 4 * DT:.4f})")
assert abs(S_m[1:-1].mean() / (2 * 4 * DT) - 1) < 0.02


# --- 2. Oscillation in noise: f_peak --------------------------------------

signal = np.sin(2 * np.pi * 37.3 * t) + 2 * rng.standard_normal(t.size)
f_sw, S_sw = psd(signal, DT, segment_length=1.0)
f_sm, S_sm = multitaper_psd(signal, DT, half_bandwidth=1.0)
peak_w = peak_frequency(f_sw, S_sw, f_min=10, f_max=100)
peak_m = peak_frequency(f_sm, S_sm, f_min=10, f_max=100)
print(f"37.3 Hz oscillation: f_peak Welch {peak_w:.1f} Hz, "
      f"multitaper {peak_m:.1f} Hz")
assert abs(peak_m - 37.3) <= 1.0


# --- 3. Brunel network: E population rate in each regime ------------------

if RUN_NETWORK:
    from network.run_brunel import REGIMES, run_brunel

    network = {}
    for name in REGIMES:
        result = run_brunel(**REGIMES[name])
        rate = np.asarray(result['rateE'].rate / Hz)
        dt = float(result['rateE'].clock.dt / second)
        rate = rate[int(0.2 / dt):]                       # drop the transient
        f_nw, S_nw = psd(rate, dt, segment_length=0.4)
        f_nm, S_nm = multitaper_psd(rate, dt, half_bandwidth=5.0)
        network[name] = (f_nw, S_nw, f_nm, S_nm)
        print(f"{name:8s} f_peak (1-500 Hz): Welch "
              f"{peak_frequency(f_nw, S_nw, 1, 500):6.1f} Hz, multitaper "
              f"{peak_frequency(f_nm, S_nm, 1, 500):6.1f} Hz")


# --- Figure ---------------------------------------------------------------

def plot_spectra(ax, f_w, S_w, f_m, S_m, title, f_min, f_max):
    keep_w, keep_m = f_w <= f_max, f_m <= f_max
    ax.semilogy(f_w[keep_w], S_w[keep_w], color='0.6', label='Welch')
    ax.semilogy(f_m[keep_m], S_m[keep_m], color='k', label='multitaper')
    peak = peak_frequency(f_m, S_m, f_min, f_max)
    ax.axvline(peak, color='tab:red', ls='--',
               label=f'$f_{{peak}}$ = {peak:.1f} Hz')
    ax.set_title(title, loc='left')
    ax.set_xlabel('frequency (Hz)')
    ax.legend(fontsize=8)


rows = [(f_w, S_w, f_m, S_m, 'White noise', 10, 100),
        (f_sw, S_sw, f_sm, S_sm, '37.3 Hz oscillation + noise', 10, 100)]
if RUN_NETWORK:
    rows += [(*network[name], f'Brunel {name}, E rate', 1, 500)
             for name in network]
n_cols = 2
n_rows = int(np.ceil(len(rows) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, 3 * n_rows),
                         squeeze=False)
for ax, row in zip(axes.flat, rows):
    plot_spectra(ax, *row)
for ax in axes.flat[len(rows):]:
    ax.set_visible(False)

fig.tight_layout()
out = os.path.join(ROOT, 'tests', 'output', 'psd_tests.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150)
print(f"all checks passed, figure saved to {out}")
