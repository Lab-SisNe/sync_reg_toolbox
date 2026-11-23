# Returns the firing rate of each cell and the mean firing rate of each
# population

"""
Firing rate - user guide
========================

Metric
    Time-averaged firing rate of neuron i over an observation interval of
    duration T, and the population mean over its N neurons:
        nu_i = n_i / T,        nu_bar = 1/N sum_i nu_i
    with n_i the number of spikes of neuron i in the interval. Silent
    neurons count as nu_i = 0.

Functions
    neuron_rates_monitor(spike_monitor, n_neurons, t_start, t_end, dt=None)
        nu_i (Hz) of every neuron of a SpikeMonitor
    mean_rate_monitor(spike_monitor, n_neurons, t_start, t_end, dt=None)
        nu_bar (Hz) of the neurons of a SpikeMonitor
    firing_rate(result, t_start=0.0, t_end=None, dt=None)
        (nu_bar_E, nu_bar_I) from the dict returned by run_brunel

Example
    from measures.FR import firing_rate, neuron_rates_monitor
    rate_E, rate_I = firing_rate(result, t_start=0.2)
    nu_i = neuron_rates_monitor(result['spE'], result['NE'], 0.2, 2.0)

Notes
    Times in seconds; spikes in [t_start, t_end) are counted. The rate hides
    when the spikes occur: combine it with the regularity measures (ISI_CV,
    CV2, LV) and the synchrony measures. dt (optional) is the step of the
    grid the spike times lie on; given, the window is selected in whole
    steps (see time_grid).

    Leave dt out for spike times that are not on a grid (continuous
    times, or jittered or recorded data): with dt, such times raise a
    ValueError.
"""

import numpy as np
from brian2 import second

from time_grid import in_window


def neuron_rates_monitor(spike_monitor, n_neurons, t_start, t_end, dt=None):
    """Firing rate nu_i = n_i / T (eq. 1.2) in Hz of each of the n_neurons
    cells of a SpikeMonitor, with the spikes counted in [t_start, t_end)
    (seconds) and T = t_end - t_start. Returns an array of n_neurons rates
    (0 for silent cells).
    """
    T = t_end - t_start
    if T <= 0:
        raise ValueError("t_end must be greater than t_start")
    idx = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    keep = in_window(t, t_start, t_end, dt)
    n_i = np.bincount(idx[keep], minlength=n_neurons)
    return n_i / T                        # eq. 1.2


def mean_rate_monitor(spike_monitor, n_neurons, t_start, t_end, dt=None):
    """Mean firing rate (eq. 1.3) in Hz of the cells in a SpikeMonitor.

    First computes each neuron's rate n_i / T (eq. 1.2), then averages
    over all n_neurons (silent cells count as 0). Spikes are counted in
    [t_start, t_end) (seconds).
    """
    rates = neuron_rates_monitor(spike_monitor, n_neurons, t_start, t_end, dt)
    return np.mean(rates)                 # eq. 1.3


def firing_rate(result, t_start=0.0, t_end=None, dt=None):
    """Mean firing rate (Hz) per population, from the dict returned by run_brunel.

    t_end defaults to the end of the simulation (from the rate monitor).
    dt: step of the spike-time grid (the simulation step), optional.
    Returns (rate_E, rate_I).
    """
    if t_end is None:
        rm = result['rateE']
        t_end = float(rm.t[-1] / second) + float(rm.clock.dt / second)
    rate_E = mean_rate_monitor(result['spE'], result['NE'], t_start, t_end,
                               dt)
    rate_I = mean_rate_monitor(result['spI'], result['NI'], t_start, t_end,
                               dt)
    return rate_E, rate_I
