"""
Fano factor of spike counts (F) - user guide
============================================

Metric
    Variability of a neuron's spike count n(k) in consecutive windows k of
    width w (Fano 1947):
        F(w) = Var_k[n(k)] / E_k[n(k)]
    with the sample variance (n - 1 normalization) over the windows.
    1 = Poisson (at any w), < 1 = more regular, > 1 = bursty or
    rate-modulated on time scales up to w.

Functions
    fano_factor(ts, bin_size, t_start, t_end, dt=None,
                min_spikes=MIN_SPIKES)
        F of one spike train
    fano_factor_population(trains, bin_size, t_start, t_end, dt=None,
                           min_spikes=MIN_SPIKES)
        F of every neuron

Example
    from sync_reg_toolbox.measures.FF import fano_factor_population
    ff = fano_factor_population(trains, bin_size=0.1, t_start=0.2,
                                t_end=2.0)
    np.nanmean(ff)

Notes
    trains is a list of spike-time arrays, one per neuron (seconds).
    [t_start, t_end) is divided into windows [t_start + k w,
    t_start + (k + 1) w); an incomplete last window is left out. Neurons
    with fewer than min_spikes spikes in the windows get NaN (MIN_SPIKES =
    20 by default, helpers/trains; never fewer than 1, the least the
    formula needs): a neuron with a single spike has F = 1 exactly, the
    Poisson value, however it fires, so sparsely firing neurons would pull
    a mean toward 1. F depends on w: for a renewal
    process it tends to CV_ISI^2 as w grows, and slow rate changes raise it
    once the windows are long enough to see them. dt (optional) is the
    step of the grid the spike times lie on; given, the windows are
    computed in whole steps (see helpers/time_grid), and t_start and
    bin_size must be multiples of dt. Leave it out for times off a grid:
    with dt they raise a ValueError.
"""

import numpy as np

from sync_reg_toolbox.helpers.time_grid import n_bins
from sync_reg_toolbox.helpers.trains import MIN_SPIKES, binned_counts


def fano_factor(ts, bin_size, t_start, t_end, dt=None,
                min_spikes=MIN_SPIKES):
    """F = Var_k[n(k)] / E_k[n(k)] of the spike train ts, with n(k) its
    spike counts in the windows of width bin_size (seconds) that fit in
    [t_start, t_end). NaN with fewer than min_spikes spikes in them (at
    least 1: the mean count must be positive)."""
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    n_windows = n_bins(t_start, t_end, bin_size)
    if n_windows < 2:
        raise ValueError("need at least two windows in [t_start, t_end)")
    n = binned_counts(ts, bin_size, t_start, n_windows, dt)
    if n.sum() < max(min_spikes, 1):
        return np.nan
    return n.var(ddof=1) / n.mean()


def fano_factor_population(trains, bin_size, t_start, t_end, dt=None,
                           min_spikes=MIN_SPIKES):
    """F of every neuron, in the same windows."""
    return np.array([fano_factor(ts, bin_size, t_start, t_end, dt,
                                 min_spikes)
                     for ts in trains], dtype=float)
