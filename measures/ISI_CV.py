"""
Coefficient of variation of interspike intervals (CV_ISI) - user guide
=====================================================================

Metric
    Global irregularity of a neuron's firing:
        CV_ISI = sigma_I / mu_I
    with mu_I and sigma_I the mean and the sample standard deviation
    (n - 1 normalization) of its interspike intervals I_k = t_(k+1) - t_k.
    0 = periodic, 1 = Poisson, > 1 = bursty or rate-modulated.

Functions
    isi_cv(ts)
        CV_ISI of one sorted spike train
    isi_cv_population(trains, t_start=0.0, t_end=None, dt=None)
        CV_ISI of every neuron, from its spikes in [t_start, t_end)

Example
    from measures.ISI_CV import isi_cv_population
    cv = isi_cv_population(trains, t_start=0.2)
    np.nanmedian(cv)

Notes
    trains is a list of spike-time arrays, one per neuron (seconds).
    Neurons with fewer than 3 spikes get NaN. CV_ISI uses all intervals at
    once, so a slow change of the rate inflates it even for clock-like
    firing; CV2 and LV are robust to this. dt (optional) is the step of
    the grid the spike times lie on; given, the window is selected in whole
    steps (see helpers/time_grid). Leave it out for times off a grid: with
    dt they raise a ValueError. t_end=None means up to the last spike.
"""

import numpy as np

from helpers.trains import window


def isi_cv(ts):
    """CV_ISI = sigma_I / mu_I of the sorted spike train ts; NaN with fewer
    than 3 spikes (the sample standard deviation needs 2 intervals)."""
    I = np.diff(ts)
    if len(I) < 2:
        return np.nan
    mu, sigma = I.mean(), I.std(ddof=1)
    return sigma / mu if mu > 0 else np.nan


def isi_cv_population(trains, t_start=0.0, t_end=None, dt=None):
    """CV_ISI of every neuron, from its spikes in [t_start, t_end)."""
    return np.array([isi_cv(window(ts, t_start, t_end, dt)) for ts in trains],
                    dtype=float)
