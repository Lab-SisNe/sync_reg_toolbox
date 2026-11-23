# Returns the local variation LV of each cell

"""
Local variation (L_V) - user guide
==================================

Metric
    Irregularity of each neuron from adjacent interval pairs (Shinomoto et
    al. 2003), squaring the normalized difference:
        L_V,i = 3/(n - 2) sum_k ((I_(k+1) - I_k) / (I_(k+1) + I_k))^2
    over its n - 1 interspike intervals. 0 = periodic, 1 = Poisson,
    > 1 = bursty; a gamma process of order k gives L_V = 3 / (2k + 1).

Functions
    lv_monitor(spike_monitor, n_neurons, t_start=0.0, t_end=None, dt=None)
        L_V of every neuron of a SpikeMonitor
    lv(result, t_start=0.0, t_end=None, dt=None)
        (lv_E, lv_I) from the dict returned by run_brunel

Example
    from measures.LV import lv
    lv_E, lv_I = lv(result, t_start=0.2)

Notes
    Neurons with fewer than 3 spikes get NaN. Like CV2, L_V is robust to
    slow rate changes. dt (optional) is the step of the grid the spike
    times lie on; given, the window is selected in whole steps (see
    time_grid).

    Leave dt out for spike times that are not on a grid (continuous
    times, or jittered or recorded data): with dt, such times raise a
    ValueError.
"""

import numpy as np
from brian2 import second

from time_grid import in_window


def lv_monitor(spike_monitor, n_neurons, t_start=0.0, t_end=None, dt=None):
    """Local variation LV (eq. 1.9) of every neuron recorded by a SpikeMonitor.

    Neurons with fewer than 3 spikes (< 2 ISIs, so no adjacent pair)
    get NaN. Only spikes in [t_start, t_end) (seconds) are used;
    t_end=None means up to the last spike.
    """
    idx = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    keep = in_window(t, t_start, t_end, dt)
    idx, t = idx[keep], t[keep]

    order = np.lexsort((t, idx))          # sort by neuron, then time
    idx, t = idx[order], t[order]

    lv = np.full(n_neurons, np.nan)
    bounds = np.flatnonzero(np.diff(idx)) + 1
    for ids, ts in zip(np.split(idx, bounds), np.split(t, bounds)):
        if len(ts) < 3:
            continue
        intervals = np.diff(ts)
        i_curr = intervals[:-1]
        i_next = intervals[1:]
        # 3/(n_i - 2) * sum over the n_i - 2 adjacent pairs = 3 * mean
        lv[ids[0]] = 3 * np.mean(((i_next - i_curr) / (i_next + i_curr)) ** 2)
    return lv


def lv(result, t_start=0.0, t_end=None, dt=None):
    """LV for all cells, from the dict returned by run_brunel.

    dt: step of the spike-time grid (the simulation step), optional.
    Returns (lv_E, lv_I); use np.nanmedian / np.nanmean to summarize.
    """
    lv_E = lv_monitor(result['spE'], result['NE'], t_start, t_end, dt)
    lv_I = lv_monitor(result['spI'], result['NI'], t_start, t_end, dt)
    return lv_E, lv_I
