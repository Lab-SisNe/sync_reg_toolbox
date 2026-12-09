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
    lv(ts, min_spikes=MIN_SPIKES)
        L_V of one sorted spike train
    lv_population(trains, t_start=0.0, t_end=None, dt=None,
                  min_spikes=MIN_SPIKES)
        L_V of every neuron, from its spikes in [t_start, t_end)

Example
    from sync_reg_toolbox.measures.LV import lv_population
    values = lv_population(trains, t_start=0.2)

Notes
    trains is a list of spike-time arrays, one per neuron (seconds).
    Neurons with fewer than min_spikes spikes in the window get NaN
    (MIN_SPIKES = 20 by default, helpers/trains; never fewer than 3, the
    least the formula needs), so that the measure is not dominated by the
    few intervals of sparsely firing neurons. Like CV2, L_V is robust to
    slow changes of the rate. dt (optional) is the step of the grid the
    spike times lie on; given, the window is selected in whole steps (see
    helpers/time_grid). Leave it out for times off a grid: with dt they
    raise a ValueError.
"""

import numpy as np

from sync_reg_toolbox.helpers.trains import MIN_SPIKES, window


def lv(ts, min_spikes=MIN_SPIKES):
    """L_V of the sorted spike train ts; NaN with fewer than min_spikes
    spikes (at least 3: no pair of adjacent intervals)."""
    if len(ts) < max(min_spikes, 3):
        return np.nan
    I = np.diff(ts)
    I_k, I_next = I[:-1], I[1:]
    # 3/(n - 2) times the sum over the n - 2 adjacent pairs = 3 times the mean
    return 3 * np.mean(((I_next - I_k) / (I_next + I_k)) ** 2)


def lv_population(trains, t_start=0.0, t_end=None, dt=None,
                  min_spikes=MIN_SPIKES):
    """L_V of every neuron, from its spikes in [t_start, t_end)."""
    return np.array([lv(window(ts, t_start, t_end, dt), min_spikes)
                     for ts in trains],
                    dtype=float)
