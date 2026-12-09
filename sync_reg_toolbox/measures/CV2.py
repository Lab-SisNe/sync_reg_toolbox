"""
Local coefficient of variation (CV2) - user guide
=================================================

Metric
    Irregularity of a neuron measured on adjacent pairs of interspike
    intervals only (Holt et al. 1996):
        CV2 = 1/(n - 2) sum_k 2 |I_(k+1) - I_k| / (I_(k+1) + I_k)
    over its n - 1 intervals. 0 = periodic, 1 = Poisson.

Functions
    cv2(ts, min_spikes=MIN_SPIKES)
        CV2 of one sorted spike train
    cv2_population(trains, t_start=0.0, t_end=None, dt=None,
                   min_spikes=MIN_SPIKES)
        CV2 of every neuron, from its spikes in [t_start, t_end)

Example
    from sync_reg_toolbox.measures.CV2 import cv2_population
    values = cv2_population(trains, t_start=0.2)

Notes
    trains is a list of spike-time arrays, one per neuron (seconds).
    Neurons with fewer than min_spikes spikes in the window get NaN
    (MIN_SPIKES = 20 by default, helpers/trains; never fewer than 3, the
    least the formula needs), so that the measure is not dominated by the
    few intervals of sparsely firing neurons. A slow change of the rate
    affects adjacent intervals almost equally, so CV2 stays low for regular
    firing with a drifting rate, where CV_ISI is inflated. dt (optional) is
    the step of the grid the spike times lie on; given, the window is
    selected in whole steps (see helpers/time_grid). Leave it out for times
    off a grid: with dt they raise a ValueError.
"""

import numpy as np

from sync_reg_toolbox.helpers.trains import MIN_SPIKES, window


def cv2(ts, min_spikes=MIN_SPIKES):
    """CV2 of the sorted spike train ts; NaN with fewer than min_spikes
    spikes (at least 3: no pair of adjacent intervals)."""
    if len(ts) < max(min_spikes, 3):
        return np.nan
    I = np.diff(ts)
    I_k, I_next = I[:-1], I[1:]
    return np.mean(2 * np.abs(I_next - I_k) / (I_next + I_k))


def cv2_population(trains, t_start=0.0, t_end=None, dt=None,
                   min_spikes=MIN_SPIKES):
    """CV2 of every neuron, from its spikes in [t_start, t_end)."""
    return np.array([cv2(window(ts, t_start, t_end, dt), min_spikes)
                     for ts in trains],
                    dtype=float)
