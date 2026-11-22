# Returns the Fano factir for all cells in the network

"""
Fano factor of spike trains - user guide
=====================================================================

Metric
    Fano factor of each neuron's spike count:
        FF_i = var_N / mu_N
    with var_N and mu_N the variance and mean of the number of spikes.

Functions
    def fano_factor(result, t_start=0.0):
        Fano factor of every neuron of a SpikeMonitor

Example
    from measures.ISI_CV import isi_cv
    FF_E, FF_I = fano_factor(result, t_start=0.2)
    FF_E

"""

import numpy as np
from brian2 import ms, second

def fano_factor(result, t_start=0.2, t_stop=None, bin_size=0.1):
    """Per-neuron Fano factor of spike counts in time bins.

    Parameters
    ----------
    t_start, t_stop : float
        Analysis window in seconds (t_stop defaults to end of simulation).
    bin_size : float
        Counting window in seconds (e.g. 0.05-0.1 s).

    Returns
    -------
    FF : list[np.ndarray]
        Fano factor of each E and each I neuron (NaN for silent neurons).
    """
    FF = []
    for key in ('spE', 'spI'):
        mon = result[key]
        t = np.asarray(mon.t / second)
        i = np.asarray(mon.i)
        N = mon.source.N
        t_end = float(mon.clock.t / second) if t_stop is None else t_stop

        edges = np.arange(t_start, t_end + 1e-12, bin_size)
        counts, _, _ = np.histogram2d(i, t, bins=[np.arange(N + 1), edges])
        # counts has shape (N, n_bins) and includes zero-count neurons

        mu = counts.mean(axis=1)
        var = counts.var(axis=1, ddof=1)
        ff = np.full(N, np.nan)
        active = mu > 0
        ff[active] = var[active] / mu[active]
        FF.append(ff)
    return FF