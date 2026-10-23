# Simple examples of measures/cross_correlation.py with known answers, and a
# figure of each cross-correlogram.
#
# Run from the repository root:
#   python tests/test_cross_correlation.py

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import second
from scipy.ndimage import gaussian_filter1d

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from measures.autocovariance import oscillation_period
from measures.cross_correlation import cross_correlogram, cross_correlogram_pair

RUN_NETWORK = True          # set to False to skip the Brunel simulations

T = 100.0                   # s, duration of the example spike trains
BIN = 1e-3                  # s, lag bin
MAX_LAG = 0.05              # s
rng = np.random.default_rng(0)


def poisson(rate, t_end=T):
    return np.sort(rng.uniform(0, t_end, rng.poisson(rate * t_end)))


# --- 1. Definition: count of spike pairs at each lag, per T and per bin ---

x, y = poisson(5, 20.0), poisson(8, 20.0)
lags, R = cross_correlogram_pair(x, y, BIN, MAX_LAG, 0, 20.0)
K = len(lags) // 2
edges = (np.arange(-K, K + 2) - 0.5) * BIN
counts = np.histogram(np.subtract.outer(y, x).ravel(), edges)[0]
assert np.allclose(R, counts / (20.0 * BIN))


# --- 2. Independent Poisson trains: flat at nu_i nu_j (1 - |tau|/T) -------

x, y = poisson(20), poisson(30)
lags, R_ind = cross_correlogram_pair(x, y, BIN, MAX_LAG, 0, T)
flat = 20 * 30 * (1 - np.abs(lags) / T)
print(f"independent: mean R / (nu_i nu_j) = {np.mean(R_ind / flat):.3f} "
      f"(expected 1)")
assert abs(np.mean(R_ind / flat) - 1) < 0.02
# normalize=True divides by the same expected level, pair by pair
_, R_norm = cross_correlogram_pair(x, y, BIN, MAX_LAG, 0, T, normalize=True)
assert np.allclose(R_norm, R_ind / (x.size / T * y.size / T
                                    * (1 - np.abs(lags) / T)))


# --- 3. j fires 5 ms after i: peak at tau = +5 ms -------------------------

x = poisson(20)
follow = x[rng.random(x.size) < 0.5]                 # half of i's spikes ...
y = np.sort(np.concatenate([follow + 0.005 + 0.001 * rng.standard_normal(
    follow.size), poisson(10)]))                     # ... 5 ms later, jittered
lags, R_delay = cross_correlogram_pair(x, y, BIN, MAX_LAG, 0, T)
print(f"j follows i by 5 ms: peak at {lags[np.argmax(R_delay)] * 1e3:.0f} ms")
assert np.isclose(lags[np.argmax(R_delay)], 0.005)


# --- 4. Common input: both cells receive spikes from a shared source ------

shared = poisson(10)
x = np.sort(np.concatenate([shared + 0.001 * rng.standard_normal(shared.size),
                            poisson(10)]))
y = np.sort(np.concatenate([shared + 0.001 * rng.standard_normal(shared.size),
                            poisson(10)]))
lags, R_common = cross_correlogram_pair(x, y, BIN, MAX_LAG, 0, T)
print(f"common input: peak at {lags[np.argmax(R_common)] * 1e3:.0f} ms")
assert lags[np.argmax(R_common)] == 0


# --- 5. Brunel network: population-averaged correlogram of E pairs --------

if RUN_NETWORK:
    from network.run_brunel import REGIMES, run_brunel

    T_START = 0.2
    # finer lag bins for the fast rhythms, and lags shown in the figure
    BINS = {'SR': 0.2e-3, 'SI_fast': 0.2e-3, 'AI': 0.5e-3, 'SI_slow': 1e-3}
    SHOW = {'SR': 0.01, 'SI_fast': 0.04, 'AI': 0.04, 'SI_slow': 0.1}
    network = {}
    for name in REGIMES:
        result = run_brunel(**REGIMES[name])
        # normalized: 1 = as many spike pairs as independent cells
        lags_net, R_E, R_I = cross_correlogram(result, BINS[name], 0.1,
                                               t_start=T_START, normalize=True)
        R_mean = np.nanmean(R_E, axis=0)
        K = len(lags_net) // 2
        # side peak: first peak of the (lightly smoothed) excess R - 1
        excess = gaussian_filter1d(R_mean - 1, 2)
        period, height = oscillation_period(lags_net[K:], excess[K:])
        network[name] = (lags_net, R_mean, SHOW[name])
        print(f"{name:8s} R(0) = {R_mean[K]:5.2f} x independent, "
              f"side peak at {period * 1e3:5.1f} ms")


# --- Figure ---------------------------------------------------------------

def plot_ccg(ax, lags, R, title, flat=None, show=None, ylabel='R(τ) (Hz²)'):
    ax.plot(lags * 1e3, R, color='0.3', lw=0.8, drawstyle='steps-mid')
    if flat is not None:
        ax.plot(lags * 1e3, flat, color='tab:red', ls='--',
                label='independent cells')
        ax.legend(fontsize=8, loc='upper right')
    ax.axvline(0, color='0.8', lw=0.8, zorder=0)
    if show is not None:
        ax.set_xlim(-show * 1e3, show * 1e3)
    ax.set_title(title, loc='left')
    ax.set_xlabel('lag τ = t_j − t_i (ms)')
    ax.set_ylabel(ylabel)


rows = [(lags, R_ind, 'Independent Poisson (20 and 30 Hz)',
         20 * 30 * (1 - np.abs(lags) / T)),
        (lags, R_delay, 'j fires 5 ms after i', None),
        (lags, R_common, 'Common input', None)]
if RUN_NETWORK:
    rows += [(lags_net, R_mean, f'Brunel {name}, mean over 500 E pairs',
              np.ones_like(lags_net), show, 'R(τ) / independent')
             for name, (lags_net, R_mean, show) in network.items()]
n_rows = int(np.ceil(len(rows) / 2))
fig, axes = plt.subplots(n_rows, 2, figsize=(11, 3 * n_rows), squeeze=False)
for ax, row in zip(axes.flat, rows):
    plot_ccg(ax, *row)
for ax in axes.flat[len(rows):]:
    ax.set_visible(False)

fig.tight_layout()
out = os.path.join(ROOT, 'tests', 'output', 'cross_correlation_tests.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150)
print(f"all checks passed, figure saved to {out}")
