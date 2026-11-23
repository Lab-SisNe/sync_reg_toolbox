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
    binned_rate_monitor(spike_monitor, n_neurons, bin_size, t_start, t_end,
                        dt=None)
        (t_m, r) for the neurons of a SpikeMonitor
    binned_rate(result, bin_size, t_start=0.0, t_end=None, dt=None)
        (t_m, r_E, r_I) from the dict returned by run_brunel

Example
    from measures.pop_rate import binned_rate
    t_m, r_E, r_I = binned_rate(result, bin_size=1e-3, t_start=0.2)

Notes
    Times in seconds, r in Hz; t_m are the bin starts and an incomplete
    last bin is discarded. Large bins smooth out fast synchrony; small bins
    are noisy: for independent Poisson neurons Var(r) = nu / (N Delta t).
    dt (optional) is the step of the grid the spike times lie on; given,
    the bins are computed in whole steps (see time_grid), and t_start and
    bin_size must be multiples of dt.

    Leave dt out for spike times that are not on a grid (continuous
    times, or jittered or recorded data): with dt, such times raise a
    ValueError.
"""

import numpy as np
from brian2 import second

from time_grid import grid_bins


def binned_rate_monitor(spike_monitor, n_neurons, bin_size, t_start, t_end,
                        dt=None):
    """Binned population rate r(t_m; Delta t) (eq. 1.25), in Hz, of the
    cells in a SpikeMonitor.

    bin_size : bin width Delta t (seconds)
    dt       : step of the spike-time grid (seconds), optional; see the
               module notes

    [t_start, t_end) (seconds) is divided into consecutive bins
    [t_m, t_m + bin_size), with t_m = t_start + m * bin_size; an incomplete
    last bin is discarded. Returns (t_m, r), where t_m are the bin starts.
    """
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    # rounded before the floor, as the spikes below: e.g. 0.5 / 1e-4 =
    # 4999.999999999999 must give 5000 bins, not 4999
    n_bins = int(np.floor(np.round((t_end - t_start) / bin_size, 6)))
    if n_bins < 1:
        raise ValueError("bin_size is larger than [t_start, t_end)")
    t_m = t_start + np.arange(n_bins) * bin_size

    # bin index m of every spike, i.e. t_m <= t_ik < t_m + bin_size.
    # Spikes that fall exactly on a bin edge can give e.g. 2.9999999999999996
    # instead of 3 because of float rounding, so round before taking floor.
    t = np.asarray(spike_monitor.t / second)
    if dt is None:
        m = np.floor(np.round((t - t_start) / bin_size, 6)).astype(int)
    else:
        m = grid_bins(t, t_start, bin_size, dt)
    m = m[(m >= 0) & (m < n_bins)]

    # total number of spikes of the population in each bin
    counts = np.bincount(m, minlength=n_bins)

    r = counts / (n_neurons * bin_size)
    return t_m, r


def binned_rate(result, bin_size, t_start=0.0, t_end=None, dt=None):
    """Binned population rate (Hz) of each population, from the dict
    returned by run_brunel.

    bin_size : bin width (seconds)
    dt       : step of the spike-time grid (the simulation step), optional

    t_end defaults to the end of the simulation (from the rate monitor).
    Returns (t_m, r_E, r_I).
    """
    if t_end is None:
        rm = result['rateE']
        t_end = float(rm.t[-1] / second) + float(rm.clock.dt / second)
    t_m, r_E = binned_rate_monitor(result['spE'], result['NE'], bin_size,
                                   t_start, t_end, dt)
    _, r_I = binned_rate_monitor(result['spI'], result['NI'], bin_size,
                                 t_start, t_end, dt)
    return t_m, r_E, r_I
