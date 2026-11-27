"""
Populations of spike trains
===========================

A population is a list of spike-time arrays, one per neuron (seconds);
trains[i] holds the spike times of neuron i, and a silent neuron has an
empty array.

Functions
    window(ts, t_start=0.0, t_end=None, dt=None)
        sorted spike times of one train in [t_start, t_end)
    active_trains(trains, t_start=0.0, t_end=None, dt=None)
        the windowed trains of the neurons that spike in the window
    draw_pairs(n, n_pairs, seed=None)
        n_pairs random pairs of distinct indices
    flatten(trains)
        (idx, t): neuron index and time of every spike
    binned_counts(ts, bin_size, t_start, n_bins, dt=None)
        spike counts of one train in consecutive bins

Notes
    dt (optional) is the step of the grid the spike times lie on; given,
    windows and bins are computed in whole steps (see time_grid).
"""

import numpy as np

from helpers.time_grid import grid_bins, in_window


def window(ts, t_start=0.0, t_end=None, dt=None):
    """Sorted spike times of the train ts in [t_start, t_end) (t_end=None:
    no upper edge)."""
    ts = np.asarray(ts, dtype=float)
    return np.sort(ts[in_window(ts, t_start, t_end, dt)])


def active_trains(trains, t_start=0.0, t_end=None, dt=None):
    """The trains windowed to [t_start, t_end), keeping only those with at
    least one spike there, in their original order."""
    windowed = (window(ts, t_start, t_end, dt) for ts in trains)
    return [ts for ts in windowed if len(ts)]


def draw_pairs(n, n_pairs, seed=None):
    """n_pairs pairs (a, b) of distinct indices in 0 .. n-1, each drawn
    independently (the same pair can come up twice)."""
    rng = np.random.default_rng(seed)
    return [rng.choice(n, size=2, replace=False) for _ in range(n_pairs)]


def flatten(trains):
    """Neuron index idx and time t of every spike of a population, neuron
    by neuron."""
    idx = np.concatenate([np.full(len(ts), k) for k, ts in enumerate(trains)]
                         + [np.zeros(0, dtype=int)]).astype(int)
    t = np.concatenate([np.asarray(ts, dtype=float) for ts in trains]
                       + [np.zeros(0)])
    return idx, t


def binned_counts(ts, bin_size, t_start, n_bins, dt=None):
    """Number of spikes of the train ts in each of n_bins consecutive bins
    [t_start + m bin_size, t_start + (m + 1) bin_size). A spike on a bin
    edge is in the bin that starts there: with dt the bins are computed in
    whole steps; without it, a value within 1e-8 bins below an integer is
    put in the next bin (as Elephant's BinnedSpikeTrain), so that float
    rounding (e.g. 0.595 / 0.005 = 118.99999999999999) cannot move it down.
    """
    ts = np.asarray(ts, dtype=float)
    if dt is None:
        bins = np.floor((ts - t_start) / bin_size + 1e-8).astype(int)
    else:
        bins = grid_bins(ts, t_start, bin_size, dt)
    bins = bins[(bins >= 0) & (bins < n_bins)]
    return np.bincount(bins, minlength=n_bins)
