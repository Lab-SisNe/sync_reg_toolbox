# Returns the CV2 of each cell

"""
Local coefficient of variation (CV2) - user guide
=================================================

Metric
    Irregularity of each neuron measured on adjacent interval pairs only
    (Holt et al. 1996):
        CV2_i = 1/(n - 2) sum_k 2 |I_(k+1) - I_k| / (I_(k+1) + I_k)
    over its n - 1 interspike intervals. 0 = periodic, 1 = Poisson.

Functions
    cv2_monitor(spike_monitor, n_neurons, t_start=0.0, t_end=None, dt=None)
        CV2 of every neuron of a SpikeMonitor
    cv2(result, t_start=0.0, t_end=None, dt=None)
        (cv2_E, cv2_I) from the dict returned by run_brunel

Example
    from measures.CV2 import cv2
    cv2_E, cv2_I = cv2(result, t_start=0.2)

Notes
    Neurons with fewer than 3 spikes get NaN. Slow rate changes affect
    adjacent intervals almost equally, so CV2 stays low for regular firing
    with a drifting rate, where CV_ISI is inflated. dt (optional) is the
    step of the grid the spike times lie on; given, the window is selected
    in whole steps (see time_grid).

    Leave dt out for spike times that are not on a grid (continuous
    times, or jittered or recorded data): with dt, such times raise a
    ValueError.
"""

import numpy as np
from brian2 import second

from time_grid import in_window


def cv2_monitor(spike_monitor, n_neurons, t_start=0.0, t_end=None, dt=None):
    """CV2 (eq. 1.7-1.8) of every neuron recorded by a SpikeMonitor.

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


def cv2(result, t_start=0.0, t_end=None, dt=None):
    """CV2 for all cells, from the dict returned by run_brunel.

    dt: step of the spike-time grid (the simulation step), optional.
    Returns (cv2_E, cv2_I); use np.nanmedian / np.nanmean to summarize.
    """
    cv2_E = cv2_monitor(result['spE'], result['NE'], t_start, t_end, dt)
    cv2_I = cv2_monitor(result['spI'], result['NI'], t_start, t_end, dt)
    return cv2_E, cv2_I
