# Returns the local variation LV of each cell

import numpy as np
from brian2 import second


def lv_monitor(spike_monitor, n_neurons, t_start=0.0):
    """Local variation LV (eq. 1.9) of every neuron recorded by a SpikeMonitor.

    Neurons with fewer than 3 spikes (< 2 ISIs, so no adjacent pair)
    get NaN. Spikes before t_start (in seconds) are ignored.
    """
    idx = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    keep = t >= t_start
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


def lv(result, t_start=0.0):
    """LV for all cells, from the dict returned by run_brunel.

    Returns (lv_E, lv_I); use np.nanmedian / np.nanmean to summarize.
    """
    lv_E = lv_monitor(result['spE'], result['NE'], t_start)
    lv_I = lv_monitor(result['spI'], result['NI'], t_start)
    return lv_E, lv_I
