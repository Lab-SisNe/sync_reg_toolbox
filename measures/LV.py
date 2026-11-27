"""
Local variation (L_V) - user guide
==================================

Metric
    Irregularity of a neuron from adjacent pairs of interspike intervals
    (Shinomoto et al. 2003), squaring their normalized difference:
        L_V = 3/(n - 2) sum_k ((I_(k+1) - I_k) / (I_(k+1) + I_k))^2
    over its n - 1 intervals. 0 = periodic, 1 = Poisson, > 1 = bursty; a
    gamma process of order k gives L_V = 3 / (2k + 1).

Functions
    lv(ts)
        L_V of one sorted spike train
    lv_population(trains, t_start=0.0, t_end=None, dt=None)
        L_V of every neuron, from its spikes in [t_start, t_end)

Example
    from measures.LV import lv_population
    values = lv_population(trains, t_start=0.2)

Notes
    trains is a list of spike-time arrays, one per neuron (seconds).
    Neurons with fewer than 3 spikes get NaN. Like CV2, L_V is robust to
    slow changes of the rate. dt (optional) is the step of the grid the
    spike times lie on; given, the window is selected in whole steps (see
    helpers/time_grid). Leave it out for times off a grid: with dt they
    raise a ValueError.
"""

import numpy as np

from helpers.trains import window


def lv(ts):
    """L_V of the sorted spike train ts; NaN with fewer than 3 spikes (no
    pair of adjacent intervals)."""
    I = np.diff(ts)
    if len(I) < 2:
        return np.nan
    I_k, I_next = I[:-1], I[1:]
    # 3/(n - 2) times the sum over the n - 2 adjacent pairs = 3 times the mean
    return 3 * np.mean(((I_next - I_k) / (I_next + I_k)) ** 2)


def lv_population(trains, t_start=0.0, t_end=None, dt=None):
    """L_V of every neuron, from its spikes in [t_start, t_end)."""
    return np.array([lv(window(ts, t_start, t_end, dt)) for ts in trains],
                    dtype=float)
