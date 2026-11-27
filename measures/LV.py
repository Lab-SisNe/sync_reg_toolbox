# Returns the local variation LV of every cell of a population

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
    lv_population(trains, t_start=0.0, t_end=None, dt=None)
        L_V of every neuron

Example
    from measures.LV import lv_population
    values = lv_population(trains, t_start=0.2)

Notes
    trains is a list of spike-time arrays, one per neuron. Neurons with
    fewer than 3 spikes get NaN. Like CV2, L_V is robust to slow rate
    changes. dt (optional) is the step of the grid the spike times lie on;
    given, the window is selected in whole steps (see time_grid).

    Leave dt out for spike times that are not on a grid (continuous
    times, or jittered or recorded data): with dt, such times raise a
    ValueError.
"""

import numpy as np

from time_grid import in_window


def lv_population(trains, t_start=0.0, t_end=None, dt=None):
    """Local variation LV (eq. 1.9) of every neuron.

    Neurons with fewer than 3 spikes (< 2 ISIs, so no adjacent pair)
    get NaN. Only spikes in [t_start, t_end) (seconds) are used;
    t_end=None means up to the last spike.
    """
    lv = np.full(len(trains), np.nan)
    for k, ts in enumerate(trains):
        ts = np.asarray(ts, dtype=float)
        ts = np.sort(ts[in_window(ts, t_start, t_end, dt)])
        if len(ts) < 3:
            continue
        intervals = np.diff(ts)
        i_curr = intervals[:-1]
        i_next = intervals[1:]
        # 3/(n_i - 2) * sum over the n_i - 2 adjacent pairs = 3 * mean
        lv[k] = 3 * np.mean(((i_next - i_curr) / (i_next + i_curr)) ** 2)
    return lv
