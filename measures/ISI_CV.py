# Returns the ISI CV of every cell of a population

"""
Coefficient of variation of interspike intervals (CV_ISI) - user guide
=====================================================================

Metric
    Global irregularity of each neuron's firing:
        CV_ISI,i = sigma_I / mu_I
    with mu_I and sigma_I the mean and the sample standard deviation
    (n - 1 normalization) of its interspike intervals I_k = t_(k+1) - t_k.
    0 = perfectly periodic, 1 = Poisson, > 1 = bursty or rate-modulated.

Functions
    isi_cv_population(trains, t_start=0.0, t_end=None, dt=None)
        CV_ISI of every neuron

Example
    from measures.ISI_CV import isi_cv_population
    cv = isi_cv_population(trains, t_start=0.2)
    np.nanmedian(cv)

Notes
    trains is a list of spike-time arrays, one per neuron. Neurons with
    fewer than 3 spikes get NaN: summarize with np.nanmean or
    np.nanmedian, or report the distribution. CV_ISI uses all intervals at
    once, so slow changes of the rate inflate it even for clock-like
    firing; CV2 and LV are robust to this. dt (optional) is the step of the
    grid the spike times lie on; given, the window is selected in whole
    steps (see time_grid).

    Leave dt out for spike times that are not on a grid (continuous
    times, or jittered or recorded data): with dt, such times raise a
    ValueError.
"""

import numpy as np

from time_grid import in_window


def isi_cv_population(trains, t_start=0.0, t_end=None, dt=None):
    """ISI CV (eq. 1.5-1.6) of every neuron.

    Neurons with fewer than 3 spikes (< 2 ISIs, so the sample std is
    undefined) get NaN. Only spikes in [t_start, t_end) (seconds) are used;
    t_end=None means up to the last spike.
    """
    cv = np.full(len(trains), np.nan)
    for k, ts in enumerate(trains):
        ts = np.asarray(ts, dtype=float)
        ts = np.sort(ts[in_window(ts, t_start, t_end, dt)])
        if len(ts) < 3:
            continue
        isi = np.diff(ts)
        mu = isi.mean()
        if mu > 0:
            cv[k] = isi.std(ddof=1) / mu
    return cv
