# Returns the mean firing rate of each population

import numpy as np
from brian2 import second


def mean_rate_monitor(spike_monitor, n_neurons, t_start, t_end):
    """Mean firing rate (eq. 1.3) in Hz of the cells in a SpikeMonitor.

    First computes each neuron's rate n_i / T (eq. 1.2), then averages
    over all n_neurons (silent cells count as 0). Spikes are counted in
    [t_start, t_end) (seconds).
    """
    T = t_end - t_start
    if T <= 0:
        raise ValueError("t_end must be greater than t_start")
    idx = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    keep = (t >= t_start) & (t < t_end)
    n_i = np.bincount(idx[keep], minlength=n_neurons)
    rates = n_i / T                       # eq. 1.2
    return np.mean(rates)                 # eq. 1.3


def firing_rate(result, t_start=0.0, t_end=None):
    """Mean firing rate (Hz) per population, from the dict returned by run_brunel.

    t_end defaults to the end of the simulation (from the rate monitor).
    Returns (rate_E, rate_I).
    """
    if t_end is None:
        rm = result['rateE']
        t_end = float(rm.t[-1] / second) + float(rm.clock.dt / second)
    rate_E = mean_rate_monitor(result['spE'], result['NE'], t_start, t_end)
    rate_I = mean_rate_monitor(result['spI'], result['NI'], t_start, t_end)
    return rate_E, rate_I
