
# Returns the CV2 of every cell of a population

"""
Local coefficient of variation (CV2) - user guide
=================================================

Metric
    Irregularity of each neuron measured on adjacent interval pairs only
    (Holt et al. 1996):
        CV2_i = 1/(n - 2) sum_k 2 |I_(k+1) - I_k| / (I_(k+1) + I_k)
    over its n - 1 interspike intervals. 0 = periodic, 1 = Poisson.

Functions
    cv2_population(trains, t_start=0.0, t_end=None, dt=None)
        CV2 of every neuron

Example
    from measures.CV2 import cv2_population
    values = cv2_population(trains, t_start=0.2)

Notes
    trains is a list of spike-time arrays, one per neuron. Neurons with
    fewer than 3 spikes get NaN. Slow rate changes affect adjacent
    intervals almost equally, so CV2 stays low for regular firing with a
    drifting rate, where CV_ISI is inflated. dt (optional) is the step of
    the grid the spike times lie on; given, the window is selected in
    whole steps (see time_grid).

    Leave dt out for spike times that are not on a grid (continuous
    times, or jittered or recorded data): with dt, such times raise a
    ValueError.
"""

import numpy as np

from time_grid import in_window


def cv2_population(trains, t_start=0.0, t_end=None, dt=None):
    """CV2 (eq. 1.7-1.8) of every neuron.

    Neurons with fewer than 3 spikes (< 2 ISIs, so no adjacent pair)
    get NaN. Only spikes in [t_start, t_end) (seconds) are used;
    t_end=None means up to the last spike.
    """
    cv2 = np.full(len(trains), np.nan)
    for k, ts in enumerate(trains):
        ts = np.asarray(ts, dtype=float)
        ts = np.sort(ts[in_window(ts, t_start, t_end, dt)])
        if len(ts) < 3:
            continue
        intervals = np.diff(ts)
        i_curr = intervals[:-1]
        i_next = intervals[1:]
        cv2[k] = np.mean(2 * np.abs(i_next - i_curr) / (i_next + i_curr))
    return cv2
