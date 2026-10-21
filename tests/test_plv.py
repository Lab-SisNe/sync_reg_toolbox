# Simple examples of measures/PLV.py with known answers, and a figure with
# each signal next to its PLV values.
#
# Run from the repository root:
#   python tests/test_plv.py

import os
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import second

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from measures.PLV import (instantaneous_phase, network_spikes, plv,
                          plv_monitor, plv_signals, plv_spikes,
                          population_signal)

RUN_NETWORK = True          # set to False to skip the Brunel simulation

FS = 1000.0                 # Hz, sampling rate of the example signals
T = 5.0                     # s, duration
F = 40.0                    # Hz, frequency of the example rhythm
BAND = (30, 50)             # Hz, band around F used for the phase
N = 50                      # number of channels / cells

t = np.arange(0, T, 1 / FS)
rng = np.random.default_rng(0)


def spike_monitor(trains):
    """Turn a list of spike-time arrays (s) into an object like a Brian
    SpikeMonitor (.i = neuron index, .t = spike times)."""
    i = np.concatenate([np.full(len(ts), n) for n, ts in enumerate(trains)])
    return SimpleNamespace(i=i, t=np.concatenate(trains) * second)


# --- 1. The formula: PLV = length of the average arrow ---------------------

print(f"{plv_spikes([0.5, 0.5, 0.5]):.2f}")   # all arrows aligned     -> 1
print(f"{plv_spikes([0, np.pi]):.2f}")        # opposite arrows cancel -> 0
assert np.isclose(plv_spikes([0.5, 0.5, 0.5]), 1)
assert np.isclose(plv_spikes([0, np.pi]), 0)


# --- 2. Continuous PLV: N channels, random pairs --------------------------

# locked: the same 40 Hz rhythm in every channel (each with its own fixed
# lag) plus noise; independent: pure noise
locked = np.array([np.sin(2 * np.pi * F * t + lag)
                   + 0.5 * rng.standard_normal(t.size)
                   for lag in rng.uniform(0, 2 * np.pi, N)])
noise = rng.standard_normal((N, t.size))

plv_locked = plv_signals(locked, FS, BAND, n_pairs=200, seed=1)
plv_noise = plv_signals(noise, FS, BAND, n_pairs=200, seed=1)
print(f"continuous  locked: {plv_locked.mean():.2f}   "
      f"noise: {plv_noise.mean():.2f}")
assert plv_locked.mean() > 0.9
assert plv_noise.mean() < 0.3


# --- 3. Spike-derived PLV: each cell vs the population phase --------------

# population signal y(t): a rate-like 40 Hz rhythm, peaks at t = n / F
population = 1 + np.cos(2 * np.pi * F * t) + 0.5 * rng.standard_normal(t.size)

# locked cells fire at the peaks, in 80% of the cycles with 1 ms jitter;
# random cells are Poisson at 20 Hz
peaks = np.arange(1, T * F) / F
locked_trains = []
for _ in range(N):
    fired = peaks[rng.random(peaks.size) < 0.8]
    locked_trains.append(np.sort(fired + 0.001 * rng.standard_normal(fired.size)))
locked_cells = spike_monitor(locked_trains)
random_cells = spike_monitor([t[rng.random(t.size) < 20 / FS]
                              for _ in range(N)])

plv_locked_cells = plv_monitor(locked_cells, N, population, 1 / FS,
                               t_start=0, t_end=T, freq_band=BAND)
plv_random_cells = plv_monitor(random_cells, N, population, 1 / FS,
                               t_start=0, t_end=T, freq_band=BAND)
print(f"spikes      locked: {plv_locked_cells.mean():.2f}   "
      f"random: {plv_random_cells.mean():.2f}")
assert plv_locked_cells.mean() > 0.8
assert plv_random_cells.mean() < 0.2     # chance ~ sqrt(pi / 4M) ~ 0.09


# --- 4. Spike-derived PLV of the Brunel network ---------------------------

if RUN_NETWORK:
    from network.run_brunel import run_brunel

    result = run_brunel()
    plv_network = plv(result, freq_band=(80, 140), t_start=0.2)
    print(f"Brunel network: {np.nanmean(plv_network):.2f}")  # NaN = silent
    assert np.nanmax(plv_network) <= 1 + 1e-12


# --- Figure ---------------------------------------------------------------

def plot_channels(ax, signals, title):
    keep = t < 0.2
    ax.plot(t[keep] * 1e3, signals[0, keep], label='channel 0')
    ax.plot(t[keep] * 1e3, signals[1, keep] - 4, label='channel 1')
    ax.set_title(title, loc='left')
    ax.set_yticks([])
    ax.legend(loc='upper right', fontsize=8)


def plot_raster(ax, cells, y, dt, freq_band, title, t0=0.0, window=0.25):
    """Spikes of the first 30 cells, with cos(phase) of the population
    signal above them: its peaks are phase 0."""
    ts = np.asarray(cells.t / second)
    ids = np.asarray(cells.i)
    keep = (ids < 30) & (ts >= t0) & (ts < t0 + window)
    ax.plot(ts[keep] * 1e3, ids[keep], '|', ms=4)
    ty = np.arange(len(y)) * dt
    phase = instantaneous_phase(y, 1 / dt, freq_band)
    keep = (ty >= t0) & (ty < t0 + window)
    ax.plot(ty[keep] * 1e3, 36 + 4 * np.cos(phase[keep]), color='k',
            label='cos(population phase)')
    ax.set_title(title, loc='left')
    ax.set_ylabel('cell')
    ax.set_ylim(-1, 46)
    ax.legend(loc='upper right', fontsize=8)


def plot_histogram(ax, values, what):
    values = values[np.isfinite(values)]
    ax.hist(values, bins=np.linspace(0, 1, 41))
    ax.axvline(values.mean(), color='k', ls='--')
    ax.set_title(f'PLV per {what} (mean {values.mean():.2f})', loc='left')
    ax.set_xlim(0, 1)


rows = 5 if RUN_NETWORK else 4
fig, axes = plt.subplots(rows, 2, figsize=(11, 2.4 * rows),
                         gridspec_kw=dict(width_ratios=[2, 1]))

plot_channels(axes[0, 0], locked, 'Continuous, locked channels')
plot_histogram(axes[0, 1], plv_locked, 'pair')
plot_channels(axes[1, 0], noise, 'Continuous, independent noise')
plot_histogram(axes[1, 1], plv_noise, 'pair')
plot_raster(axes[2, 0], locked_cells, population, 1 / FS, BAND,
            'Spikes locked to the population peaks')
plot_histogram(axes[2, 1], plv_locked_cells, 'neuron')
plot_raster(axes[3, 0], random_cells, population, 1 / FS, BAND,
            'Spikes at random times (Poisson)')
plot_histogram(axes[3, 1], plv_random_cells, 'neuron')
if RUN_NETWORK:
    y, dt = population_signal(result)
    plot_raster(axes[4, 0], network_spikes(result), y, dt, (80, 140),
                'Brunel network', t0=0.2, window=0.1)
    plot_histogram(axes[4, 1], plv_network, 'neuron')
for ax in axes[:, 0]:
    ax.set_xlabel('time (ms)')
for ax in axes[:, 1]:
    ax.set_xlabel('PLV')

fig.tight_layout()
out = os.path.join(ROOT, 'tests', 'output', 'plv_tests.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150)
print(f"all checks passed, figure saved to {out}")
