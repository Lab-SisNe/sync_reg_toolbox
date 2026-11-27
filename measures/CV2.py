"""
Local coefficient of variation (CV2) - user guide
=================================================

Metric
    Irregularity of a neuron measured on adjacent pairs of interspike
    intervals only (Holt et al. 1996):
        CV2 = 1/(n - 2) sum_k 2 |I_(k+1) - I_k| / (I_(k+1) + I_k)
    over its n - 1 intervals. 0 = periodic, 1 = Poisson.

Functions
    cv2(ts)
        CV2 of one sorted spike train
    cv2_population(trains, t_start=0.0, t_end=None, dt=None)
        CV2 of every neuron, from its spikes in [t_start, t_end)

Example
    from measures.CV2 import cv2_population
    values = cv2_population(trains, t_start=0.2)

Notes
    trains is a list of spike-time arrays, one per neuron (seconds).
    Neurons with fewer than 3 spikes get NaN. A slow change of the rate
    affects adjacent intervals almost equally, so CV2 stays low for regular
    firing with a drifting rate, where CV_ISI is inflated. dt (optional) is
    the step of the grid the spike times lie on; given, the window is
    selected in whole steps (see helpers/time_grid). Leave it out for times
    off a grid: with dt they raise a ValueError.
"""

import numpy as np

from helpers.trains import window


def cv2(ts):
    """CV2 of the sorted spike train ts; NaN with fewer than 3 spikes (no
    pair of adjacent intervals)."""
    I = np.diff(ts)
    if len(I) < 2:
        return np.nan
    I_k, I_next = I[:-1], I[1:]
    return np.mean(2 * np.abs(I_next - I_k) / (I_next + I_k))


def cv2_population(trains, t_start=0.0, t_end=None, dt=None):
    """CV2 of every neuron, from its spikes in [t_start, t_end)."""
    return np.array([cv2(window(ts, t_start, t_end, dt)) for ts in trains],
                    dtype=float)
