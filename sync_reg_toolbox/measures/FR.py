"""
Firing rate - user guide
========================

Metric
    Time-averaged firing rate of a neuron over an interval of duration T,
    and the mean over the N neurons of a population:
        nu_i = n_i / T,        nu_bar = 1/N sum_i nu_i
    with n_i the number of spikes of neuron i in the interval. Silent
    neurons count as nu_i = 0.

Functions
    firing_rate(ts, t_start, t_end, dt=None)
        nu (Hz) of one spike train
    firing_rate_population(trains, t_start, t_end, dt=None)
        nu_i (Hz) of every neuron
    mean_firing_rate(trains, t_start, t_end, dt=None)
        nu_bar (Hz) of a population

Example
    from sync_reg_toolbox.measures.FR import (
        firing_rate_population, mean_firing_rate)
    nu_i = firing_rate_population(trains, t_start=0.2, t_end=2.0)
    nu_bar = mean_firing_rate(trains, 0.2, 2.0)

Notes
    trains is a list of spike-time arrays, one per neuron. Times in
    seconds; the spikes in [t_start, t_end) are counted. The rate says
    nothing about when the spikes occur: combine it with the regularity
    and synchrony measures. dt (optional) is the step of the grid the spike
    times lie on; given, the window is selected in whole steps (see
    helpers/time_grid). Leave it out for times off a grid (e.g. jittered
    or recorded spikes): with dt they raise a ValueError.
"""

import numpy as np

from sync_reg_toolbox.helpers.time_grid import in_window


def firing_rate(ts, t_start, t_end, dt=None):
    """nu = n / T (Hz): the number n of spikes of the train ts in
    [t_start, t_end), over T = t_end - t_start."""
    T = t_end - t_start
    if T <= 0:
        raise ValueError("t_end must be greater than t_start")
    n = np.count_nonzero(in_window(ts, t_start, t_end, dt))
    return n / T


def firing_rate_population(trains, t_start, t_end, dt=None):
    """nu_i (Hz) of every neuron (0 for silent ones)."""
    return np.array([firing_rate(ts, t_start, t_end, dt) for ts in trains],
                    dtype=float)


def mean_firing_rate(trains, t_start, t_end, dt=None):
    """nu_bar = 1/N sum_i nu_i (Hz), silent neurons included."""
    return np.mean(firing_rate_population(trains, t_start, t_end, dt))
