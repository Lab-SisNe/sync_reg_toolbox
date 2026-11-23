# Returns the ISI CV for all cells in the network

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
    isi_cv_monitor(spike_monitor, n_neurons, t_start=0.0, t_end=None,
                   dt=None)
        CV_ISI of every neuron of a SpikeMonitor
    isi_cv(result, t_start=0.0, t_end=None, dt=None)
        (cv_E, cv_I) from the dict returned by run_brunel

Example
    from measures.ISI_CV import isi_cv
    cv_E, cv_I = isi_cv(result, t_start=0.2)
    np.nanmedian(cv_E)

Notes
    Neurons with fewer than 3 spikes get NaN: summarize with np.nanmean or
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
from brian2 import second

from time_grid import in_window


def isi_cv_monitor(spike_monitor, n_neurons, t_start=0.0, t_end=None,
                   dt=None):
    """ISI CV (eq. 1.5-1.6) of every neuron recorded by a SpikeMonitor.

    Neurons with fewer than 3 spikes (< 2 ISIs, so the sample std is
    undefined) get NaN. Only spikes in [t_start, t_end) (seconds) are used;
    t_end=None means up to the last spike.
    """
    idx = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    keep = in_window(t, t_start, t_end, dt)
    idx, t = idx[keep], t[keep]

    order = np.lexsort((t, idx))          # sort by neuron, then time
    idx, t = idx[order], t[order]

    cv = np.full(n_neurons, np.nan)
    bounds = np.flatnonzero(np.diff(idx)) + 1
    for ids, ts in zip(np.split(idx, bounds), np.split(t, bounds)):
        if len(ts) < 3:
            continue
        isi = np.diff(ts)
        mu = isi.mean()
        if mu > 0:
            cv[ids[0]] = isi.std(ddof=1) / mu
    return cv


def isi_cv(result, t_start=0.0, t_end=None, dt=None):
    """ISI CV for all cells, from the dict returned by run_brunel.

    dt: step of the spike-time grid (the simulation step), optional.
    Returns (cv_E, cv_I); use np.nanmedian / np.nanmean to summarize.
    """
    cv_E = isi_cv_monitor(result['spE'], result['NE'], t_start, t_end, dt)
    cv_I = isi_cv_monitor(result['spI'], result['NI'], t_start, t_end, dt)
    return cv_E, cv_I


