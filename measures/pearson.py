"""
Binned Pearson correlation - user guide
=======================================

Metric
    Zero-lag correlation of the spike counts n_i(m), n_j(m) of two neurons
    in consecutive time bins m of width Delta:
        rho_ij = Cov[n_i, n_j] / (sigma_ni sigma_nj)
    between -1 and 1; a population is summarized by the mean over pairs.

Functions
    pearson(n_i, n_j)
        rho_ij of two spike-count vectors (NaN if either is constant)
    pearson_pairs(trains, bin_size, t_start, t_end, n_pairs=500, seed=None,
                  dt=None)
        rho_ij of random pairs of neurons of a population

Example
    from measures.pearson import pearson, pearson_pairs
    from helpers.trains import binned_counts
    rho = pearson(binned_counts(ts_a, 5e-3, 0.2, 360),
                  binned_counts(ts_b, 5e-3, 0.2, 360))
    rho_pairs = pearson_pairs(trains, bin_size=5e-3, t_start=0.2, t_end=2.0)

Notes
    trains is a list of spike-time arrays, one per neuron (seconds). An
    incomplete last bin is left out. rho depends strongly on the bin width
    (only coincidences closer than about a bin count), is noisy at low
    rates, and only captures linear relations between counts. dt (optional)
    is the step of the grid the spike times lie on; given, the window and
    the bins are computed in whole steps (see helpers/time_grid), and
    t_start and bin_size must be multiples of dt. Leave it out for times
    off a grid: with dt they raise a ValueError.
"""

import numpy as np

from helpers.trains import active_trains, binned_counts, draw_pairs


def pearson(n_i, n_j):
    """rho_ij = Cov[n_i, n_j] / (sigma_ni sigma_nj) of two spike-count
    vectors; NaN if either has zero variance."""
    d_i = n_i - n_i.mean()
    d_j = n_j - n_j.mean()
    den = np.sqrt(np.sum(d_i**2) * np.sum(d_j**2))
    if den == 0:
        return np.nan
    return np.sum(d_i * d_j) / den


def pearson_pairs(trains, bin_size, t_start, t_end, n_pairs=500, seed=None,
                  dt=None):
    """rho_ij of n_pairs random pairs of distinct neurons that spike in the
    bins of width bin_size (s) that fit in [t_start, t_end). NaN if fewer
    than two neurons spike."""
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    # bins that fit in [t_start, t_end); the 1e-8 margin keeps e.g.
    # 0.3 / 0.1 = 2.9999999999999996 at 3
    n_bins = int(np.floor((t_end - t_start) / bin_size + 1e-8))
    if n_bins < 2:
        raise ValueError("need at least two bins in [t_start, t_end)")
    t_stop = t_start + n_bins * bin_size
    trains = active_trains(trains, t_start, t_stop, dt)
    if len(trains) < 2:
        return np.full(n_pairs, np.nan)

    return np.array([pearson(binned_counts(trains[a], bin_size, t_start,
                                           n_bins, dt),
                             binned_counts(trains[b], bin_size, t_start,
                                           n_bins, dt))
                     for a, b in draw_pairs(len(trains), n_pairs, seed)])
