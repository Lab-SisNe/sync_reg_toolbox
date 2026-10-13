# Returns the CV2 of each cell

import numpy as np
from brian2 import second


def cv2_monitor(spike_monitor, n_neurons, t_start=0.0):
    """CV2 (eq. 1.7-1.8) of every neuron recorded by a SpikeMonitor.

    Neurons with fewer than 3 spikes (< 2 ISIs, so no adjacent pair)
    get NaN. Spikes before t_start (in seconds) are ignored.
    """
    idx = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    keep = t >= t_start
    idx, t = idx[keep], t[keep]

    order = np.lexsort((t, idx))          # sort by neuron, then time
    idx, t = idx[order], t[order]

    cv2 = np.full(n_neurons, np.nan)
    bounds = np.flatnonzero(np.diff(idx)) + 1
    for ids, ts in zip(np.split(idx, bounds), np.split(t, bounds)):
        if len(ts) < 3:
            continue
        intervals = np.diff(ts)
        i_curr = intervals[:-1]
        i_next = intervals[1:]
        cv2[ids[0]] = np.mean(2 * np.abs(i_next - i_curr) / (i_next + i_curr))
    return cv2


def cv2(result, t_start=0.0):
    """CV2 for all cells, from the dict returned by run_brunel.

    Returns (cv2_E, cv2_I); use np.nanmedian / np.nanmean to summarize.
    """
    cv2_E = cv2_monitor(result['spE'], result['NE'], t_start)
    cv2_I = cv2_monitor(result['spI'], result['NI'], t_start)
    return cv2_E, cv2_I
