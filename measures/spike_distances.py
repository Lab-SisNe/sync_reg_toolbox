"""
ISI-distance and SPIKE-distance - user guide
============================================

Metric
    Parameter-free, time-resolved dissimilarities of two spike trains
    (Kreuz et al. 2007, 2013), between 0 (identical) and 1:
    - ISI-distance profile: relative difference of the interspike
      intervals that contain t,
          D_I(t) = |I_A(t) - I_B(t)| / max(I_A(t), I_B(t)),
      sensitive to differences in local firing rate only;
    - SPIKE-distance profile S(t): distances of the spikes around t
      (previous and following spike of each train) to the nearest spike of
      the other train, interpolated in time and normalized by the local
      intervals; sensitive to spike timing.
    The distances D_I and D_S are the time averages of the profiles.

Functions
    isi_profile(ts_a, ts_b, t_start, t_end)
        (edges, values): D_I(t) is piecewise constant
    isi_distance(ts_a, ts_b, t_start, t_end)
        D_I of two sorted, non-empty spike trains
    spike_profile(ts_a, ts_b, t_start, t_end)
        (edges, s_start, s_end): S(t) is piecewise linear
    spike_distance(ts_a, ts_b, t_start, t_end)
        D_S of two sorted, non-empty spike trains
    isi_distance_pairs / spike_distance_pairs(trains, t_start, t_end,
                                              n_pairs=500, seed=None,
                                              dt=None)
        distances of random pairs of neurons of a population
    auxiliary_spikes(ts, t_start, t_end)
        the spikes added before the first and after the last spike

Example
    from measures.spike_distances import spike_distance_pairs, spike_profile
    d = spike_distance_pairs(trains, t_start=0.2, t_end=2.0)
    edges, s_start, s_end = spike_profile(ts_a, ts_b, 0.2, 2.0)

Notes
    trains is a list of spike-time arrays, one per neuron. Times in
    seconds; spikes must lie in [t_start, t_end]. Values agree with
    PySpike 0.9 (Mulansky and Kreuz 2016), whose treatment of the edges
    this module follows (auxiliary_spikes).
    Two trains with the same rate but shifted spikes have D_I = 0 and
    D_S > 0: the two distances are complementary. dt (optional, in the
    *_pairs functions) is the step of the grid the spike times lie on;
    given, the window is selected in whole steps (see helpers/time_grid).
    Leave it out for times off a grid: with dt they raise a ValueError.
"""

import numpy as np

from helpers.trains import active_trains, draw_pairs


def auxiliary_spikes(ts, t_start, t_end):
    """The sorted, non-empty spike train ts with a spike added at each end,
    so that every time in [t_start, t_end] lies between two spikes.

    Kreuz et al. (2013) put them at t_start and t_end. As in PySpike 0.9,
    an edge interval is never shorter than the neighbouring interspike
    interval, so they are at min(t_start, t_1 - (t_2 - t_1)) and
    max(t_end, t_M + (t_M - t_(M-1))). A single spike gets them at t_start
    and t_end.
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

    As in PySpike 0.9, the auxiliary spikes are also nearest spikes of the
    other train, and the Delta t of an auxiliary spike is that of the
    first (or last) real spike of its train.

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


def spike_distance_pairs(trains, t_start, t_end, n_pairs=500, seed=None,
                         dt=None):
    """D_S of n_pairs random pairs of distinct neurons that spike in
    [t_start, t_end). NaN if fewer than two neurons spike."""
    return _pairs(spike_distance, trains, t_start, t_end, n_pairs, seed, dt)
