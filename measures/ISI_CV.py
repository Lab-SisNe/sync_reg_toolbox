# Returns the ISI CV for all cells in the network

import numpy as np
from brian2 import second


def isi_cv_monitor(spike_monitor, n_neurons, t_start=0.0):
    """ISI CV (eq. 1.5-1.6) of every neuron recorded by a SpikeMonitor.

    Neurons with fewer than 3 spikes (< 2 ISIs, so the sample std is
    undefined) get NaN. Spikes before t_start (in seconds) are ignored.
    """
    idx = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    keep = t >= t_start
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


def isi_cv(result, t_start=0.0):
    """ISI CV for all cells, from the dict returned by run_brunel.

    Returns (cv_E, cv_I); use np.nanmedian / np.nanmean to summarize.
    """
    cv_E = isi_cv_monitor(result['spE'], result['NE'], t_start)
    cv_I = isi_cv_monitor(result['spI'], result['NI'], t_start)
    return cv_E, cv_I


