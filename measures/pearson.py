# Returns the binned Pearson correlation coefficient of two spike-count
# vectors and of random pairs of cells

"""
Binned Pearson correlation - user guide
=======================================

Metric
    Zero-lag correlation of the spike counts n_i(m), n_j(m) of two neurons
    in consecutive time bins m of width Delta:
        rho_ij = Cov[n_i, n_j] / (sigma_ni sigma_nj)
    between -1 and 1; the network is summarized by the mean over many pairs.

Functions
    binned_counts(ts, bin_size, t_start, n_bins, dt=None)
        spike counts of one train in each bin
    pearson(n_i, n_j)
        rho_ij of two count vectors (NaN if either is constant)
    pearson_pairs(trains, bin_size, t_start, t_end, n_pairs=500, seed=None,
                  dt=None)
        rho_ij of random pairs of spiking neurons of a population

Example
    from measures.pearson import pearson_pairs
    rho = pearson_pairs(trains, bin_size=5e-3, t_start=0.2, t_end=2.0)
    np.nanmean(rho)

Notes
    trains is a list of spike-time arrays, one per neuron. Times in
    seconds; an incomplete last bin is discarded. rho depends strongly on
    the bin width (coincidences closer than the bin count), is noisy for
    low rates, and only captures linear count relations. dt (optional) is
    the step of the grid the spike times lie on; given, the window and the
    bins are computed in whole steps (see time_grid), and t_start and
    bin_size must be multiples of dt.

    Leave dt out for spike times that are not on a grid (continuous
    times, or jittered or recorded data): with dt, such times raise a
    ValueError.
"""

import numpy as np

from time_grid import grid_bins, in_window


def binned_counts(ts, bin_size, t_start, n_bins, dt=None):
    """n(m): number of spikes of the train ts in each of the n_bins bins of
    width bin_size starting at t_start. With dt, the bins are computed in
    whole steps of dt.
    """
    if dt is None:
        # A spike exactly on a bin edge can give e.g. 0.595 / 0.005 =
        # 118.99999999999999 instead of 119 because of float rounding. As
        # in Elephant (BinnedSpikeTrain, tolerance=1e-8), a value within
        # 1e-8 bins below an integer is put in the next bin.
        bins = np.floor((ts - t_start) / bin_size + 1e-8).astype(int)
    else:
        bins = grid_bins(ts, t_start, bin_size, dt)
    bins = bins[(bins >= 0) & (bins < n_bins)]
    return np.bincount(bins, minlength=n_bins)


def pearson(n_i, n_j):
    """rho_ij (eq. 1.15) between two binned spike-count vectors; NaN if
    either count vector has zero variance.
    """
    d_i = n_i - n_i.mean()
    d_j = n_j - n_j.mean()
    den = np.sqrt(np.sum(d_i**2) * np.sum(d_j**2))
    if den == 0:
        return np.nan
    return np.sum(d_i * d_j) / den


def pearson_pairs(trains, bin_size, t_start, t_end, n_pairs=500, seed=None,
                  dt=None):
    """Binned Pearson correlation coefficient (eq. 1.15) of n_pairs random
    pairs of neurons of a population.

    [t_start, t_end) (seconds) is divided into bins of width bin_size
    (seconds); an incomplete last bin is discarded. Pairs of distinct
    neurons are drawn among those with at least one spike in the binned
    interval. dt: step of the spike-time grid, optional (see the module
    notes). Returns an array with one coefficient per pair (NaN if fewer
    than two cells spiked).
    """
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    # same margin as in binned_counts: e.g. 0.3 / 0.1 = 2.9999999999999996
    # must give 3 bins, not 2
    n_bins = int(np.floor((t_end - t_start) / bin_size + 1e-8))
    if n_bins < 2:
        raise ValueError("need at least two bins in [t_start, t_end)")
    t_stop = t_start + n_bins * bin_size

    # spike trains in the binned interval, of the neurons that spiked in it
    windowed = []
    for ts in trains:
        ts = np.asarray(ts, dtype=float)
        ts = ts[in_window(ts, t_start, t_stop, dt)]
        if len(ts):
            windowed.append(ts)

    if len(windowed) < 2:
        return np.full(n_pairs, np.nan)

    rng = np.random.default_rng(seed)
    values = np.empty(n_pairs)
    for k in range(n_pairs):
        a, b = rng.choice(len(windowed), size=2, replace=False)
        n_a = binned_counts(windowed[a], bin_size, t_start, n_bins, dt)
        n_b = binned_counts(windowed[b], bin_size, t_start, n_bins, dt)
        values[k] = pearson(n_a, n_b)
    return values
