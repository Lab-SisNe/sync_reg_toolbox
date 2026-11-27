# Returns the cross-correlation function (cross-correlogram) of two spike
# trains and of random pairs of cells

"""
Cross-correlogram - user guide
==============================

Metric
    Cross-correlation function of two spike trains x_i, x_j:
        R_ij(tau) = 1/T int_0^T x_i(t) x_j(t + tau) dt
    the number of spike pairs separated by t_j - t_i = tau per unit time
    (Hz^2), estimated with lag bins. A peak at tau = 0 means near-
    coincident spikes, a peak at tau > 0 that j tends to fire after i,
    side peaks a shared rhythm. Independent trains give
    R = nu_i nu_j (1 - |tau|/T).

Functions
    cross_correlogram(ts_i, ts_j, bin_size, max_lag, t_start, t_end,
                      normalize=False, dt=None)
        (lags, R) of two spike trains
    cross_correlogram_pairs(trains, bin_size, max_lag, t_start, t_end,
                            n_pairs=500, seed=None, normalize=False,
                            dt=None)
        (lags, R) with one row per random pair of neurons of a population

Example
    from measures.cross_correlation import cross_correlogram_pairs
    lags, R = cross_correlogram_pairs(trains, 1e-3, 0.05, 0.2, 2.0,
                                      normalize=True)
    R.mean(axis=0)              # population average, 1 = independent

Notes
    trains is a list of spike-time arrays, one per neuron. Times in
    seconds. normalize=True divides by the level of independent cells,
    nu_i nu_j (1 - |tau|/T) (averaged over the pairs in
    cross_correlogram_pairs), so that 1 = chance. A correlogram peak does
    not imply a direct connection: common input or co-varying rates
    produce it too. dt (optional) is the step of the grid the spike times
    lie on; given, the window and the lag bins are computed in whole steps
    (see time_grid), and bin_size must be a multiple of dt.

    Leave dt out for spike times that are not on a grid (continuous
    times, or jittered or recorded data): with dt, such times raise a
    ValueError.
"""

import numpy as np

from time_grid import grid_steps, in_window, whole_steps


def cross_correlogram(ts_i, ts_j, bin_size, max_lag, t_start, t_end,
                      normalize=False, dt=None):
    """Cross-correlogram R_ij(tau) of two spike trains (eq. R_ij):

        R_ij(tau) = 1/T int_0^T x_i(t) x_j(t + tau) dt,

    with x_i, x_j sums of Dirac deltas, i.e. the number of spike pairs
    (one of i, one of j) separated by t_j - t_i = tau, per unit time. A
    peak at tau > 0 means that j tends to fire after i.

    Spikes in [t_start, t_end) (seconds) are used, T = t_end - t_start.
    Lags are binned with bins of width bin_size centred on
    tau = k * bin_size, k = -K .. K, K = round(max_lag / bin_size); bin k
    holds the differences (k - 1/2) bin_size <= t_j - t_i < (k + 1/2)
    bin_size. R is the number of pairs in each bin divided by
    T * bin_size, in Hz^2 (1/s^2).

    Independent Poisson trains with rates nu_i, nu_j give
    R = nu_i nu_j (1 - |tau|/T): the factor comes from dividing by T while
    only T - |tau| of the recording can contain pairs at lag tau, and is
    negligible for |tau| << T. Passing the same train twice gives the
    autocorrelogram, with the self-pairs of every spike at tau = 0.

    normalize : if True, return R / (nu_i nu_j (1 - |tau|/T)), the ratio to
                the value expected for independent trains with the same
                rates (1 = no correlation, 2 = twice as many pairs as
                chance); NaN if either train has no spikes
    dt        : step of the spike-time grid (seconds), optional; given,
                the window and the lag bins are computed in whole steps

    Returns (lags, R), lags in seconds.
    """
    ts_i = np.sort(np.asarray(ts_i, dtype=float))
    ts_j = np.sort(np.asarray(ts_j, dtype=float))
    ts_i = ts_i[in_window(ts_i, t_start, t_end, dt)]
    ts_j = ts_j[in_window(ts_j, t_start, t_end, dt)]
    K = int(round(max_lag / bin_size))
    lags = np.arange(-K, K + 1) * bin_size

    # all differences t_j - t_i near the lag range: for each spike of i,
    # the spikes of j within (K + 1) bins; the binning below decides which
    # ones fall in the range
    reach = (K + 1) * bin_size
    lo = np.searchsorted(ts_j, ts_i - reach, side='left')
    hi = np.searchsorted(ts_j, ts_i + reach, side='left')
    n_per_spike = hi - lo
    first = np.repeat(lo, n_per_spike)
    offset = np.arange(n_per_spike.sum()) - np.repeat(
        np.cumsum(n_per_spike) - n_per_spike, n_per_spike)
    if dt is None:
        diffs = ts_j[first + offset] - np.repeat(ts_i, n_per_spike)
        # bin index; rounding guards differences on a bin edge against
        # float error (spike times on the simulation grid)
        k = np.floor(np.round(diffs / bin_size + 0.5, 6)).astype(int) + K
    else:
        # differences d in whole steps, bins of n steps: bin k holds
        # (k - 1/2) n <= d < (k + 1/2) n, i.e. k = floor((2 d + n) / (2 n))
        n = whole_steps(bin_size, dt, 'bin_size')
        d = (grid_steps(ts_j, dt)[first + offset]
             - np.repeat(grid_steps(ts_i, dt), n_per_spike))
        k = (2 * d + n) // (2 * n) + K
    k = k[(k >= 0) & (k <= 2 * K)]
    counts = np.bincount(k, minlength=2 * K + 1)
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
    """Cross-correlograms R_ij(tau) of n_pairs random pairs of neurons of a
    population (see cross_correlogram).

    Pairs of distinct neurons (i, j) are drawn among those with at least
    one spike in [t_start, t_end) (seconds). Returns (lags, R), with R of
    shape (n_pairs, number of lags), one correlogram per pair (all NaN if
    fewer than two cells spiked); R.mean(axis=0) is the population-averaged
    correlogram.

    normalize : if True, every correlogram is divided by the level expected
                for independent cells averaged over the drawn pairs,
                <nu_i nu_j> (1 - |tau|/T), so that R.mean(axis=0) is
                sum R_ij / sum nu_i nu_j (1 = independent cells). Averaging
                each pair's own ratio instead would be dominated by pairs
                with few spikes, whose chance coincidences give huge ratios.
    dt        : step of the spike-time grid (seconds), optional; see
                cross_correlogram
    """
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    K = int(round(max_lag / bin_size))
    lags = np.arange(-K, K + 1) * bin_size

    # spike trains in the window, of the neurons that spiked in it
    windowed = []
    for ts in trains:
        ts = np.asarray(ts, dtype=float)
        ts = np.sort(ts[in_window(ts, t_start, t_end, dt)])
        if len(ts):
            windowed.append(ts)

    R = np.full((n_pairs, len(lags)), np.nan)
    if len(windowed) < 2:
        return lags, R

    rng = np.random.default_rng(seed)
    T = t_end - t_start
    rate_products = np.empty(n_pairs)
    for k in range(n_pairs):
        a, b = rng.choice(len(windowed), size=2, replace=False)
        R[k] = cross_correlogram(windowed[a], windowed[b], bin_size, max_lag,
                                 t_start, t_end, dt=dt)[1]
        rate_products[k] = len(windowed[a]) * len(windowed[b]) / T ** 2
    if normalize:
        R /= rate_products.mean() * (1 - np.abs(lags) / T)
    return lags, R
