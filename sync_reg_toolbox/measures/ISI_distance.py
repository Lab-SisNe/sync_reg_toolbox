"""
ISI-distance - user guide
=========================

Metric
    Parameter-free, time-resolved dissimilarity of two spike trains
    (Kreuz et al. 2007), between 0 (identical) and 1: the profile is the
    relative difference of the interspike intervals that contain t,
        D_I(t) = |I_A(t) - I_B(t)| / max(I_A(t), I_B(t)),
    and the distance D_I is its time average. Sensitive to differences in
    local firing rate only.

Functions
    isi_profile(ts_a, ts_b, t_start, t_end)
        (edges, values): D_I(t) is piecewise constant
    isi_distance(ts_a, ts_b, t_start, t_end)
        D_I of two sorted, non-empty spike trains
    isi_distance_pairs(trains, t_start, t_end, n_pairs=500, seed=None,
                       dt=None)
        D_I of random pairs of neurons of a population
    auxiliary_spikes(ts, t_start, t_end)
        the spikes added before the first and after the last spike

Example
    from sync_reg_toolbox.measures.ISI_distance import (
        isi_distance_pairs, isi_profile)
    d = isi_distance_pairs(trains, t_start=0.2, t_end=2.0)
    edges, values = isi_profile(ts_a, ts_b, 0.2, 2.0)

Notes
    trains is a list of spike-time arrays, one per neuron. Times in
    seconds; spikes must lie in [t_start, t_end]. Values agree with
    PySpike 0.9 (Mulansky and Kreuz 2016), whose treatment of the edges
    (Satuvuori et al. 2017) this module follows (auxiliary_spikes);
    SPIKE_distance.py uses the same edges. Two trains with the same rate
    but shifted spikes have D_I = 0 and SPIKE-distance D_S > 0: the two
    distances are complementary. dt (optional, in isi_distance_pairs) is
    the step of the grid the spike times lie on; given, the window is
    selected in whole steps (see helpers/time_grid). Leave it out for
    times off a grid: with dt they raise a ValueError.
"""

import numpy as np

from sync_reg_toolbox.helpers.trains import active_trains, draw_pairs


def auxiliary_spikes(ts, t_start, t_end):
    """The sorted, non-empty spike train ts with a spike added at each end,
    so that every time in [t_start, t_end] lies between two spikes.

    Kreuz et al. (2013) put them at t_start and t_end. As in Satuvuori
    et al. (2017) and PySpike 0.9, an edge interval is never shorter than
    the neighbouring interspike interval, so they are at
    min(t_start, t_1 - (t_2 - t_1)) and max(t_end, t_M + (t_M - t_(M-1))).
    A single spike gets them at t_start and t_end.
    """
    if len(ts) > 1:
        first = min(t_start, 2 * ts[0] - ts[1])
        last = max(t_end, 2 * ts[-1] - ts[-2])
    else:
        first, last = t_start, t_end
    return np.concatenate(([first], ts, [last]))


def _check(ts_a, ts_b, t_start, t_end):
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    for ts in (ts_a, ts_b):
        if len(ts) == 0:
            raise ValueError("spike trains must not be empty")
        if ts[0] < t_start or ts[-1] > t_end:
            raise ValueError("spikes must lie in [t_start, t_end]")


def _intervals(ts_a, ts_b, t_start, t_end):
    """The trains with their auxiliary spikes, and the edges of the
    intervals between consecutive events of both trains: t_start, every
    spike, t_end."""
    ts_a = np.asarray(ts_a, dtype=float)
    ts_b = np.asarray(ts_b, dtype=float)
    _check(ts_a, ts_b, t_start, t_end)
    aux = [auxiliary_spikes(ts, t_start, t_end) for ts in (ts_a, ts_b)]
    edges = np.unique(np.clip(np.concatenate(aux), t_start, t_end))
    return aux, edges


def _previous(ts_aux, t):
    """Index k of the previous spike, ts_aux[k] <= t < ts_aux[k+1]."""
    return np.searchsorted(ts_aux, t, side='right') - 1


def isi_profile(ts_a, ts_b, t_start, t_end):
    """D_I(t) = |I_A(t) - I_B(t)| / max(I_A(t), I_B(t)) of two sorted,
    non-empty spike trains (Kreuz et al. 2007), with I_n(t) the interspike
    interval of train n that contains t. D_I(t) is piecewise constant:
    returns (edges, values), D_I(t) = values[k] for
    edges[k] <= t < edges[k+1]."""
    aux, edges = _intervals(ts_a, ts_b, t_start, t_end)
    mid = 0.5 * (edges[:-1] + edges[1:])
    isi_a, isi_b = [np.diff(s)[_previous(s, mid)] for s in aux]
    values = np.abs(isi_a - isi_b) / np.maximum(isi_a, isi_b)
    return edges, values


def isi_distance(ts_a, ts_b, t_start, t_end):
    """D_I = 1/(t_end - t_start) int D_I(t) dt, the time average of
    isi_profile."""
    edges, values = isi_profile(ts_a, ts_b, t_start, t_end)
    return np.sum(values * np.diff(edges)) / (t_end - t_start)


def _pairs(distance, trains, t_start, t_end, n_pairs, seed, dt):
    """distance(ts_a, ts_b, t_start, t_end) of n_pairs random pairs of
    distinct neurons that spike in [t_start, t_end)."""
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    trains = active_trains(trains, t_start, t_end, dt)
    if len(trains) < 2:
        return np.full(n_pairs, np.nan)
    return np.array([distance(trains[a], trains[b], t_start, t_end)
                     for a, b in draw_pairs(len(trains), n_pairs, seed)])


def isi_distance_pairs(trains, t_start, t_end, n_pairs=500, seed=None,
                       dt=None):
    """D_I of n_pairs random pairs of distinct neurons that spike in
    [t_start, t_end). NaN if fewer than two neurons spike."""
    return _pairs(isi_distance, trains, t_start, t_end, n_pairs, seed, dt)
