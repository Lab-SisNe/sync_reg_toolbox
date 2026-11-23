# Returns the Fano factor of the spike counts of each cell

"""
Fano factor of spike counts (F) - user guide
============================================

Metric
    Variability of each neuron's spike count n_i(k) in consecutive windows
    k of width w:
        F_i(w) = Var_k[n_i(k)] / E_k[n_i(k)]
    with the sample variance (n - 1 normalization) over the n windows.
    1 = Poisson (at any w), < 1 = more regular than Poisson, > 1 = bursty
    or rate-modulated on time scales up to w.

Functions
    fano_factor_monitor(spike_monitor, n_neurons, bin_size, t_start, t_end,
                        dt=None)
        F_i of every neuron of a SpikeMonitor
    fano_factor(result, bin_size=0.1, t_start=0.0, t_end=None, dt=None)
        (ff_E, ff_I) from the dict returned by run_brunel

Example
    from measures.FF import fano_factor
    ff_E, ff_I = fano_factor(result, bin_size=0.1, t_start=0.2)
    np.nanmean(ff_E)

Notes
    Times in seconds; [t_start, t_end) is divided into windows
    [t_start + k w, t_start + (k + 1) w) and an incomplete last window is
    discarded. Neurons without spikes in the windows get NaN: summarize
    with np.nanmean or np.nanmedian. F depends on w: for a renewal process
    it tends to CV_ISI^2 as w grows, and slow rate changes raise it once
    the windows are long enough to see them. dt (optional) is the step of
    the grid the spike times lie on; given, the windows are computed in
    whole steps (see time_grid), and t_start and bin_size must be
    multiples of dt.

    Leave dt out for spike times that are not on a grid (continuous
    times, or jittered or recorded data): with dt, such times raise a
    ValueError.
"""

import numpy as np
from brian2 import second

from time_grid import grid_bins


def fano_factor_monitor(spike_monitor, n_neurons, bin_size, t_start, t_end,
                        dt=None):
    """Fano factor F_i of the spike counts of every neuron recorded by a
    SpikeMonitor.

    bin_size : counting window w (seconds), e.g. 0.05-0.1 s
    dt       : step of the spike-time grid (seconds), optional; see the
               module notes

    [t_start, t_end) (seconds) is divided into consecutive windows of width
    bin_size; an incomplete last window is discarded. The variance over the
    n windows has the n - 1 normalization. Neurons without spikes in the
    windows get NaN.
    """
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    # A spike exactly on a window edge can give e.g. 2.9999999999999996
    # windows instead of 3 because of float rounding. As in Elephant
    # (BinnedSpikeTrain, tolerance=1e-8) and pearson.binned_counts, a value
    # within 1e-8 windows below an integer is put in the next window.
    n_windows = int(np.floor((t_end - t_start) / bin_size + 1e-8))
    if n_windows < 2:
        raise ValueError("need at least two windows in [t_start, t_end)")
    idx = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    if dt is None:
        k = np.floor((t - t_start) / bin_size + 1e-8).astype(int)
    else:
        k = grid_bins(t, t_start, bin_size, dt)
    keep = (k >= 0) & (k < n_windows)

    # counts n_i(k), shape (n_neurons, n_windows), silent neurons included
    counts = np.bincount(idx[keep] * n_windows + k[keep],
                         minlength=n_neurons * n_windows)
    counts = counts.reshape(n_neurons, n_windows)

    mu = counts.mean(axis=1)
    var = counts.var(axis=1, ddof=1)
    ff = np.full(n_neurons, np.nan)
    active = mu > 0
    ff[active] = var[active] / mu[active]
    return ff


def fano_factor(result, bin_size=0.1, t_start=0.0, t_end=None, dt=None):
    """Fano factor for all cells, from the dict returned by run_brunel.

    bin_size : counting window w (seconds)
    dt       : step of the spike-time grid (the simulation step), optional

    t_end defaults to the end of the simulation (from the rate monitor).
    Returns (ff_E, ff_I); use np.nanmedian / np.nanmean to summarize.
    """
    if t_end is None:
        rm = result['rateE']
        t_end = float(rm.t[-1] / second) + float(rm.clock.dt / second)
    ff_E = fano_factor_monitor(result['spE'], result['NE'], bin_size,
                               t_start, t_end, dt)
    ff_I = fano_factor_monitor(result['spI'], result['NI'], bin_size,
                               t_start, t_end, dt)
    return ff_E, ff_I
