"""
SPIKE-distance - user guide
===========================

Metric
    Parameter-free, time-resolved dissimilarity of two spike trains
    (Kreuz et al. 2013), between 0 (identical) and 1: the profile S(t)
    gives the distances of the spikes around t (previous and following
    spike of each train) to the nearest spike of the other train,
    interpolated in time and normalized by the local intervals, and the
    distance D_S is its time average. Sensitive to spike timing.

Functions
    spike_profile(ts_a, ts_b, t_start, t_end)
        (edges, s_start, s_end): S(t) is piecewise linear
    spike_distance(ts_a, ts_b, t_start, t_end)
        D_S of two sorted, non-empty spike trains
    spike_distance_pairs(trains, t_start, t_end, n_pairs=500, seed=None,
                         dt=None)
        D_S of random pairs of neurons of a population
    nearest_spike_distance(ts, other)
        distance from each spike to the nearest spike of another train

Example
    from sync_reg_toolbox.measures.SPIKE_distance import (
        spike_distance_pairs, spike_profile)
    d = spike_distance_pairs(trains, t_start=0.2, t_end=2.0)
    edges, s_start, s_end = spike_profile(ts_a, ts_b, 0.2, 2.0)

Notes
    trains is a list of spike-time arrays, one per neuron. Times in
    seconds; spikes must lie in [t_start, t_end]. Values agree with
    PySpike 0.9 (Mulansky and Kreuz 2016), whose treatment of the edges
    (Satuvuori et al. 2017) this module follows, with the auxiliary spikes
    of ISI_distance.py. Two trains with the same rate but shifted spikes
    have ISI-distance D_I = 0 and D_S > 0: the two distances are
    complementary. dt (optional, in spike_distance_pairs) is the step of
    the grid the spike times lie on; given, the window is selected in
    whole steps (see helpers/time_grid). Leave it out for times off a
    grid: with dt they raise a ValueError.
"""

import numpy as np

from sync_reg_toolbox.measures.ISI_distance import (
    _intervals, _pairs, _previous)


def nearest_spike_distance(ts, other):
    """Distance from each spike in ts to the nearest spike of the sorted
    array other."""
    k = np.searchsorted(other, ts)
    before = other[np.maximum(k - 1, 0)]
    after = other[np.minimum(k, len(other) - 1)]
    return np.minimum(np.abs(ts - before), np.abs(after - ts))


def spike_profile(ts_a, ts_b, t_start, t_end):
    """SPIKE-distance profile S(t) of two sorted, non-empty spike trains
    (Kreuz et al. 2013).

    For train n at time t, t_P <= t < t_F are the previous and following
    spikes, x_P = t - t_P, x_F = t_F - t, x_ISI = t_F - t_P, and
    Delta t_P, Delta t_F their distances to the nearest spike of the other
    train. The dissimilarity of train n,
        S_n(t) = (Delta t_P x_F + Delta t_F x_P) / x_ISI,
    goes linearly from Delta t_P to Delta t_F, and
        S(t) = (S_1 x_ISI^(2) + S_2 x_ISI^(1)) / (2 <x_ISI>^2),
    with <x_ISI> the mean of x_ISI^(1) and x_ISI^(2), so 0 <= S(t) <= 1.

    As in Satuvuori et al. (2017) and PySpike 0.9, the auxiliary spikes
    (ISI_distance.auxiliary_spikes) are also nearest spikes of the other
    train, and the Delta t of an auxiliary spike is that of the first (or
    last) real spike of its train.

    S(t) is linear between consecutive spikes of the two trains and can
    jump at the spikes: returns (edges, s_start, s_end), S(t) going
    linearly from s_start[k] at edges[k] to s_end[k] at edges[k+1].
    """
    aux, edges = _intervals(ts_a, ts_b, t_start, t_end)
    mid = 0.5 * (edges[:-1] + edges[1:])
    t0, t1 = edges[:-1], edges[1:]

    s, x_isi = [], []
    for n in (0, 1):
        dist = nearest_spike_distance(aux[n][1:-1], aux[1 - n])
        dist = np.concatenate(([dist[0]], dist, [dist[-1]]))  # auxiliary spikes
        k = _previous(aux[n], mid)
        t_p, t_f = aux[n][k], aux[n][k + 1]
        x = t_f - t_p
        # S_n at the start and at the end of each interval
        s.append([(dist[k] * (t_f - t) + dist[k + 1] * (t - t_p)) / x
                  for t in (t0, t1)])
        x_isi.append(x)

    norm = 2 * ((x_isi[0] + x_isi[1]) / 2)**2
    s_start = (s[0][0] * x_isi[1] + s[1][0] * x_isi[0]) / norm
    s_end = (s[0][1] * x_isi[1] + s[1][1] * x_isi[0]) / norm
    return edges, s_start, s_end


def spike_distance(ts_a, ts_b, t_start, t_end):
    """D_S = 1/(t_end - t_start) int S(t) dt, the time average of
    spike_profile (exact, since S(t) is piecewise linear)."""
    edges, s_start, s_end = spike_profile(ts_a, ts_b, t_start, t_end)
    return np.sum(0.5 * (s_start + s_end) * np.diff(edges)) / (t_end - t_start)


def spike_distance_pairs(trains, t_start, t_end, n_pairs=500, seed=None,
                         dt=None):
    """D_S of n_pairs random pairs of distinct neurons that spike in
    [t_start, t_end). NaN if fewer than two neurons spike."""
    return _pairs(spike_distance, trains, t_start, t_end, n_pairs, seed, dt)
