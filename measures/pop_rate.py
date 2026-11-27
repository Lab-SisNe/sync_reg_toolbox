"""
Binned population rate - user guide
===================================

Metric
    Firing rate of a population of N neurons in consecutive bins of width
    Delta t:
        r(t_m) = 1/(N Delta t) sum_i sum_k 1[t_m <= t_ik < t_m + Delta t]
    the number of spikes in the bin, per neuron and per second.

Functions
    binned_rate(trains, bin_size, t_start, t_end, dt=None)
        (t_m, r) of a population

Example
    from measures.pop_rate import binned_rate
    t_m, r = binned_rate(trains, bin_size=1e-3, t_start=0.2, t_end=2.0)

Notes
    trains is a list of spike-time arrays, one per neuron; N = len(trains),
    silent neurons included. Times in seconds, r in Hz; t_m are the bin
    starts, and an incomplete last bin is left out. Large bins smooth out
    fast synchrony; small bins are noisy: for independent Poisson neurons
    Var(r) = nu / (N Delta t). dt (optional) is the step of the grid the
    spike times lie on; given, the bins are computed in whole steps (see
    helpers/time_grid), and t_start and bin_size must be multiples of dt.
    Leave it out for times off a grid: with dt they raise a ValueError.
"""

import numpy as np

from helpers.time_grid import grid_bins
from helpers.trains import flatten


def binned_rate(trains, bin_size, t_start, t_end, dt=None):
    """r(t_m) (Hz) of a population in the bins [t_m, t_m + bin_size),
    t_m = t_start + m bin_size, that fit in [t_start, t_end). Returns
    (t_m, r)."""
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    # rounded before the floor: e.g. 0.5 / 1e-4 = 4999.999999999999 is 5000
    n_bins = int(np.floor(np.round((t_end - t_start) / bin_size, 6)))
    if n_bins < 1:
        raise ValueError("bin_size is larger than [t_start, t_end)")
    t_m = t_start + np.arange(n_bins) * bin_size

    # bin m of every spike; rounded before the floor, so that a spike on a
    # bin edge is in the bin that starts there despite float error
    _, t = flatten(trains)
    if dt is None:
        m = np.floor(np.round((t - t_start) / bin_size, 6)).astype(int)
    else:
        m = grid_bins(t, t_start, bin_size, dt)
    counts = np.bincount(m[(m >= 0) & (m < n_bins)], minlength=n_bins)
    return t_m, counts / (len(trains) * bin_size)
