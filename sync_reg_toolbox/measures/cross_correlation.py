"""
Cross-correlogram - user guide
==============================

Metric
    Cross-correlation function (Perkel, Gerstein and Moore 1967) of two
    spike trains x_i, x_j (sums of Dirac deltas):
        R_ij(tau) = 1/T int_0^T x_i(t) x_j(t + tau) dt
    the number of spike pairs separated by t_j - t_i = tau, per unit time
    (Hz^2). A peak at tau = 0 means near-coincident spikes, a peak at
    tau > 0 that j tends to fire after i, side peaks a shared rhythm.
    Independent trains give R = nu_i nu_j (1 - |tau|/T).

Computation
    The lags are binned: bin k holds the pairs with
    (k - 1/2) bin_size <= t_j - t_i < (k + 1/2) bin_size, and R is the
    number of pairs in the bin over T bin_size.

Functions
    cross_correlogram(ts_i, ts_j, bin_size, max_lag, t_start, t_end,
                      normalize=False, dt=None)
        (lags, R) of two spike trains
    cross_correlogram_pairs(trains, bin_size, max_lag, t_start, t_end,
                            n_pairs=500, seed=None, normalize=False,
                            dt=None)
        (lags, R), one row per random pair of neurons of a population

Example
    from sync_reg_toolbox.measures.cross_correlation import (
        cross_correlogram_pairs)
    lags, R = cross_correlogram_pairs(trains, 1e-3, 0.05, 0.2, 2.0,
                                      normalize=True)
    R.mean(axis=0)              # population average, 1 = independent

Notes
    trains is a list of spike-time arrays, one per neuron (seconds).
    normalize=True divides by the level of independent trains,
    nu_i nu_j (1 - |tau|/T), so that 1 = chance. A peak does not imply a
    direct connection: common input or co-varying rates produce it too.
    Passing the same train twice gives the autocorrelogram, with every
    spike paired with itself at tau = 0. dt (optional) is the step of the
    grid the spike times lie on; given, the window and the lag bins are
    computed in whole steps (see helpers/time_grid), and bin_size must be a
    multiple of dt. Leave it out for times off a grid: with dt they raise a
    ValueError.
"""

import numpy as np

from sync_reg_toolbox.helpers.time_grid import (
    EDGE_TOLERANCE, grid_steps, whole_steps)
from sync_reg_toolbox.helpers.trains import active_trains, draw_pairs, window


def cross_correlogram(ts_i, ts_j, bin_size, max_lag, t_start, t_end,
                      normalize=False, dt=None):
    """R_ij(tau) (Hz^2) of the spike trains ts_i and ts_j, from their
    spikes in [t_start, t_end), T = t_end - t_start, at the lags
    tau = k bin_size, |tau| <= max_lag.

    normalize : divide by nu_i nu_j (1 - |tau|/T), the level of independent
                trains with the same rates (1 = chance); NaN if a train has
                no spikes

    Returns (lags, R), lags in seconds.
    """
    ts_i = window(ts_i, t_start, t_end, dt)
    ts_j = window(ts_j, t_start, t_end, dt)
    K = int(round(max_lag / bin_size))
    lags = np.arange(-K, K + 1) * bin_size

    if dt is None:
        a, b = ts_i, ts_j

        def lag_bin(d):
            # floor with the margin of time_grid: a lag on a bin edge is in
            # the upper bin despite float error
            return np.floor(d / bin_size + 0.5 + EDGE_TOLERANCE).astype(int)
    else:
        # lags d in whole steps, bins of n steps:
        # (k - 1/2) n <= d < (k + 1/2) n  <=>  k = floor((2 d + n) / (2 n))
        a, b = grid_steps(ts_i, dt), grid_steps(ts_j, dt)
        n = whole_steps(bin_size, dt, 'bin_size')

        def lag_bin(d):
            return (2 * d + n) // (2 * n)

    counts = np.zeros(2 * K + 1, dtype=np.int64)
    for t in a:
        k = lag_bin(b - t) + K          # bin of t_j - t_i for every spike of j
        counts += np.bincount(k[(k >= 0) & (k <= 2 * K)], minlength=2 * K + 1)

    T = t_end - t_start
    R = counts / (T * bin_size)
    if normalize:
        nu_i, nu_j = len(ts_i) / T, len(ts_j) / T
        if nu_i * nu_j == 0:
            return lags, np.full(len(lags), np.nan)
        R = R / (nu_i * nu_j * (1 - np.abs(lags) / T))
    return lags, R


def cross_correlogram_pairs(trains, bin_size, max_lag, t_start, t_end,
                            n_pairs=500, seed=None, normalize=False,
                            dt=None):
    """R_ij(tau) of n_pairs random pairs of distinct neurons that spike in
    [t_start, t_end). Returns (lags, R), R of shape (n_pairs, number of
    lags), all NaN if fewer than two neurons spike; R.mean(axis=0) is the
    population average.

    normalize : divide every R_ij by <nu_i nu_j> (1 - |tau|/T), the level of
                independent trains averaged over the drawn pairs, so that
                R.mean(axis=0) = sum R_ij / sum nu_i nu_j. (The mean of each
                pair's own ratio would be dominated by pairs with few
                spikes, whose chance coincidences give large ratios.)
    """
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    K = int(round(max_lag / bin_size))
    lags = np.arange(-K, K + 1) * bin_size
    trains = active_trains(trains, t_start, t_end, dt)
    if len(trains) < 2:
        return lags, np.full((n_pairs, len(lags)), np.nan)

    pairs = draw_pairs(len(trains), n_pairs, seed)
    R = np.array([cross_correlogram(trains[a], trains[b], bin_size, max_lag,
                                    t_start, t_end, dt=dt)[1]
                  for a, b in pairs])
    if normalize:
        T = t_end - t_start
        rate_products = [len(trains[a]) * len(trains[b]) / T ** 2
                         for a, b in pairs]
        R /= np.mean(rate_products) * (1 - np.abs(lags) / T)
    return lags, R
