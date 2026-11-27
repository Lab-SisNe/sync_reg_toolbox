# Returns the binned population firing rate

"""
Binned population rate - user guide
===================================

Metric
    Population firing rate in consecutive bins of width Delta t:
        r(t_m; Delta t) = 1/(N Delta t) sum_i sum_k 1[t_m <= t_ik < t_m + Delta t]
    the number of spikes of the N neurons in the bin, per neuron and per
    second.

Functions
    binned_rate(trains, bin_size, t_start, t_end, dt=None)
        (t_m, r) of a population

Example
    from measures.pop_rate import binned_rate
    t_m, r = binned_rate(trains, bin_size=1e-3, t_start=0.2, t_end=2.0)

Notes
    trains is a list of spike-time arrays, one per neuron; N = len(trains),
    silent neurons included. Times in seconds, r in Hz; t_m are the bin
    starts and an incomplete last bin is discarded. Large bins smooth out
    fast synchrony; small bins are noisy: for independent Poisson neurons
    Var(r) = nu / (N Delta t). dt (optional) is the step of the grid the
    spike times lie on; given, the bins are computed in whole steps (see
    time_grid), and t_start and bin_size must be multiples of dt.

    Leave dt out for spike times that are not on a grid (continuous
    times, or jittered or recorded data): with dt, such times raise a
    ValueError.
"""

import numpy as np

from time_grid import grid_bins


def binned_rate(trains, bin_size, t_start, t_end, dt=None):
    """Binned population rate r(t_m; Delta t) (eq. 1.25), in Hz, of the
    neurons whose spike trains are in trains.

    bin_size : bin width Delta t (seconds)
    dt       : step of the spike-time grid (seconds), optional; see the
               module notes

    [t_start, t_end) (seconds) is divided into consecutive bins
    [t_m, t_m + bin_size), with t_m = t_start + m * bin_size; an incomplete
    last bin is discarded. Returns (t_m, r), where t_m are the bin starts.
    """
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    n_neurons = len(trains)
    # rounded before the floor, as the spikes below: e.g. 0.5 / 1e-4 =
    # 4999.999999999999 must give 5000 bins, not 4999
    n_bins = int(np.floor(np.round((t_end - t_start) / bin_size, 6)))
    if n_bins < 1:
        raise ValueError("bin_size is larger than [t_start, t_end)")
    t_m = t_start + np.arange(n_bins) * bin_size

    # bin index m of every spike, i.e. t_m <= t_ik < t_m + bin_size.
    # Spikes that fall exactly on a bin edge can give e.g. 2.9999999999999996
    # instead of 3 because of float rounding, so round before taking floor.
    t = np.concatenate([np.asarray(ts, dtype=float) for ts in trains]
                       + [np.zeros(0)])
    if dt is None:
        m = np.floor(np.round((t - t_start) / bin_size, 6)).astype(int)
    else:
        m = grid_bins(t, t_start, bin_size, dt)
    m = m[(m >= 0) & (m < n_bins)]

    # total number of spikes of the population in each bin
    counts = np.bincount(m, minlength=n_bins)

    r = counts / (n_neurons * bin_size)
    return t_m, r
