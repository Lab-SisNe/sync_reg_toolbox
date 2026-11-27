# Returns the firing rate of each cell and the mean firing rate of a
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
    firing_rate_population(trains, t_start, t_end, dt=None)
        nu_i (Hz) of every neuron
    mean_firing_rate(trains, t_start, t_end, dt=None)
        nu_bar (Hz) of a population

Example
    from measures.FR import firing_rate_population, mean_firing_rate
    nu_i = firing_rate_population(trains, t_start=0.2, t_end=2.0)
    nu_bar = mean_firing_rate(trains, 0.2, 2.0)

Notes
    trains is a list of spike-time arrays, one per neuron (trains[i] holds
    the spike times of neuron i; a silent neuron has an empty array).
    Times in seconds; spikes in [t_start, t_end) are counted. The rate
    hides when the spikes occur: combine it with the regularity measures
    (ISI_CV, CV2, LV) and the synchrony measures. dt (optional) is the
    step of the grid the spike times lie on; given, the window is selected
    in whole steps (see time_grid).

    Leave dt out for spike times that are not on a grid (continuous
    times, or jittered or recorded data): with dt, such times raise a
    ValueError.
"""

import numpy as np

from time_grid import in_window


def firing_rate_population(trains, t_start, t_end, dt=None):
    """Firing rate nu_i = n_i / T (eq. 1.2) in Hz of each neuron, with the
    spikes counted in [t_start, t_end) (seconds) and T = t_end - t_start.
    Returns an array with one rate per train (0 for silent cells).
    """
    T = t_end - t_start
    if T <= 0:
        raise ValueError("t_end must be greater than t_start")
    n_i = np.array([np.count_nonzero(in_window(ts, t_start, t_end, dt))
                    for ts in trains], dtype=np.int64)
    return n_i / T                        # eq. 1.2


def mean_firing_rate(trains, t_start, t_end, dt=None):
    """Mean firing rate (eq. 1.3) in Hz of a population.

    First computes each neuron's rate n_i / T (eq. 1.2), then averages
    over all neurons (silent cells count as 0). Spikes are counted in
    [t_start, t_end) (seconds).
    """
    rates = firing_rate_population(trains, t_start, t_end, dt)
    return np.mean(rates)                 # eq. 1.3
