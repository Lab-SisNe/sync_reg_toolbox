# Returns the ISI-distance and the SPIKE-distance of random pairs of cells

"""
ISI-distance and SPIKE-distance - user guide
============================================

Metric
    Parameter-free, time-resolved dissimilarities of two spike trains
    (Kreuz et al. 2007, 2013), between 0 (identical) and 1:
    - ISI-distance profile: relative difference of the interspike
      intervals that contain t,
          D_I(t) = |I_A(t) - I_B(t)| / max(I_A(t), I_B(t))
      sensitive to differences in local firing rate only;
    - SPIKE-distance profile S(t): distances of the spikes around t
      (previous and following spike of each train) to the nearest spike of
      the other train, interpolated in time and normalized by the local
      intervals; sensitive to spike timing.
    The distances D_I and D_S are the time averages of the profiles.

Functions
    isi_profile(ts_a, ts_b, t_start, t_end)
        (edges, values): D_I(t) is piecewise constant
    isi_distance_pair(ts_a, ts_b, t_start, t_end)
        D_I of two sorted, non-empty spike trains
    spike_profile(ts_a, ts_b, t_start, t_end)
        (edges, s_start, s_end): S(t) is piecewise linear
    spike_distance_pair(ts_a, ts_b, t_start, t_end)
        D_S of two sorted, non-empty spike trains
    isi_distance_monitor / spike_distance_monitor(spike_monitor, t_start,
                                                   t_end, n_pairs=500,
                                                   seed=None, dt=None)
        distances of random pairs of spiking neurons of a SpikeMonitor
    isi_distance / spike_distance(result, t_start=0.0, t_end=None,
                                  n_pairs=500, seed=42, dt=None)
        (d_E, d_I) from the dict returned by run_brunel
    auxiliary_spikes(ts, t_start, t_end)
        edge convention: auxiliary spikes before the first and after the
        last spike, as in PySpike

Example
    from measures.spike_distances import spike_distance, spike_profile
    d_E, d_I = spike_distance(result, t_start=0.2)
    edges, s_start, s_end = spike_profile(ts_a, ts_b, 0.2, 2.0)

Notes
    Times in seconds; spikes must lie in [t_start, t_end]. Values agree
    with PySpike 0.9. Two trains with the same rate but shifted spikes have
    D_I = 0 and D_S > 0: the two distances are complementary. dt
    (optional, in the monitor and result functions) is the step of the
    grid the spike times lie on; given, the window is selected in whole
    steps (see time_grid).

    Leave dt out for spike times that are not on a grid (continuous
    times, or jittered or recorded data): with dt, such times raise a
    ValueError.
"""

import numpy as np
from brian2 import second

from time_grid import in_window


def auxiliary_spikes(ts, t_start, t_end):
    """The sorted, non-empty spike train ts with an auxiliary spike added
    at each edge of [t_start, t_end], so that every time in the interval
    lies between two spikes.

    Edge convention: Kreuz et al. (2013) put the auxiliary spikes at
    t_start and t_end. As in PySpike (0.9), an edge interval is never
    shorter than the neighbouring interspike interval, so the auxiliary
    spikes are at
        min(t_start, t_1 - (t_2 - t_1)) and max(t_end, t_M + (t_M - t_{M-1})),
    i.e. before the first spike I(t) = max(t_1 - t_start, t_2 - t_1), and
    after the last spike I(t) = max(t_end - t_M, t_M - t_{M-1}). A single
    spike gets its auxiliary spikes at t_start and t_end.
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
    """Spike trains with auxiliary spikes, and the edges of the intervals
    between consecutive events of both trains: t_start, every spike, t_end.
    """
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
    """ISI-distance profile (Kreuz et al. 2007, 2009) of two sorted,
    non-empty spike trains with spikes in [t_start, t_end] (seconds),
        D_I(t) = |I_A(t) - I_B(t)| / max(I_A(t), I_B(t)),
    where I_n(t) = t_F - t_P is the interspike interval of train n that
    contains t (t_P <= t < t_F). Edges as in auxiliary_spikes.

    D_I(t) is piecewise constant: returns (edges, values), with
    D_I(t) = values[k] for edges[k] <= t < edges[k+1]; the edges are
    t_start, the spikes of both trains and t_end.
    """
    aux, edges = _intervals(ts_a, ts_b, t_start, t_end)
    mid = 0.5 * (edges[:-1] + edges[1:])
    isi_a, isi_b = [np.diff(s)[_previous(s, mid)] for s in aux]
    values = np.abs(isi_a - isi_b) / np.maximum(isi_a, isi_b)
    return edges, values


def isi_distance_pair(ts_a, ts_b, t_start, t_end):
    """ISI-distance D_I = (1/(t_end - t_start)) int D_I(t) dt, the time
    average of isi_profile over [t_start, t_end].
    """
    edges, values = isi_profile(ts_a, ts_b, t_start, t_end)
    return np.sum(values * np.diff(edges)) / (t_end - t_start)


def nearest_spike_distance(ts, other):
    """Delta t: distance from each spike in ts to the nearest spike in the
    sorted array other.
    """
    k = np.searchsorted(other, ts)
    before = other[np.maximum(k - 1, 0)]
    after = other[np.minimum(k, len(other) - 1)]
    return np.minimum(np.abs(ts - before), np.abs(after - ts))


def spike_profile(ts_a, ts_b, t_start, t_end):
    """SPIKE-distance profile, improved version of Kreuz et al. (2013), of
    two sorted, non-empty spike trains with spikes in [t_start, t_end]
    (seconds).

    For train n at time t, t_P <= t < t_F are the corner spikes (previous
    and following), x_P = t - t_P, x_F = t_F - t, x_ISI = t_F - t_P, and
    Delta t_P, Delta t_F their distances to the nearest spike of the other
    train. The local dissimilarity of train n,
        S_n(t) = (Delta t_P x_F + Delta t_F x_P) / x_ISI,
    goes linearly from Delta t_P to Delta t_F, and
        S(t) = (S_1 x_ISI^(2) + S_2 x_ISI^(1)) / (2 <x_ISI>^2),
    with <x_ISI> = (x_ISI^(1) + x_ISI^(2)) / 2, so that 0 <= S(t) <= 1.

    Edges, as in PySpike (0.9): the auxiliary spikes of auxiliary_spikes
    are corner spikes and also count as nearest spikes of the other train
    when computing Delta t; the Delta t of an auxiliary spike is that of
    the first (or last) real spike of its train, so S_n(t) is constant
    before the first and after the last spike.

    S(t) is linear between consecutive spikes of the two trains and can
    jump at the spikes: returns (edges, s_start, s_end), with S(t) going
    linearly from s_start[k] at edges[k] to s_end[k] at edges[k+1].
    """
    aux, edges = _intervals(ts_a, ts_b, t_start, t_end)
    mid = 0.5 * (edges[:-1] + edges[1:])
    t0, t1 = edges[:-1], edges[1:]

    s, x_isi = [], []
    for n in (0, 1):
        dt = nearest_spike_distance(aux[n][1:-1], aux[1 - n])
        dt = np.concatenate(([dt[0]], dt, [dt[-1]]))   # auxiliary spikes
        k = _previous(aux[n], mid)
        t_p, t_f = aux[n][k], aux[n][k + 1]
        x = t_f - t_p
        # S_n at the start and at the end of each interval
        s.append([(dt[k] * (t_f - t) + dt[k + 1] * (t - t_p)) / x
                  for t in (t0, t1)])
        x_isi.append(x)

    norm = 2 * ((x_isi[0] + x_isi[1]) / 2)**2
    s_start = (s[0][0] * x_isi[1] + s[1][0] * x_isi[0]) / norm
    s_end = (s[0][1] * x_isi[1] + s[1][1] * x_isi[0]) / norm
    return edges, s_start, s_end


def spike_distance_pair(ts_a, ts_b, t_start, t_end):
    """SPIKE-distance D_S = (1/(t_end - t_start)) int S(t) dt, the time
    average of spike_profile over [t_start, t_end] (exact, since S(t) is
    piecewise linear).
    """
    edges, s_start, s_end = spike_profile(ts_a, ts_b, t_start, t_end)
    return np.sum(0.5 * (s_start + s_end) * np.diff(edges)) / (t_end - t_start)


def _random_pairs(pair_function, spike_monitor, t_start, t_end, n_pairs,
                  seed, dt=None):
    """pair_function(ts_a, ts_b, t_start, t_end) of n_pairs random pairs of
    distinct cells with at least one spike in [t_start, t_end).
    """
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    idx = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    keep = in_window(t, t_start, t_end, dt)
    idx, t = idx[keep], t[keep]

    order = np.lexsort((t, idx))          # sort by neuron, then time
    idx, t = idx[order], t[order]
    bounds = np.flatnonzero(np.diff(idx)) + 1
    trains = np.split(t, bounds)

    if len(trains) < 2 or len(t) == 0:
        return np.full(n_pairs, np.nan)

    rng = np.random.default_rng(seed)
    values = np.empty(n_pairs)
    for k in range(n_pairs):
        a, b = rng.choice(len(trains), size=2, replace=False)
        values[k] = pair_function(trains[a], trains[b], t_start, t_end)
    return values


def isi_distance_monitor(spike_monitor, t_start, t_end, n_pairs=500,
                         seed=None, dt=None):
    """ISI-distance D_I of n_pairs random pairs of cells in a SpikeMonitor.

    Pairs of distinct neurons are drawn among those with at least one
    spike in [t_start, t_end) (seconds), and the profile is averaged over
    [t_start, t_end]. dt: step of the spike-time grid, optional (see the
    module notes). Returns an array with one distance per pair (NaN if
    fewer than two cells spiked).
    """
    return _random_pairs(isi_distance_pair, spike_monitor, t_start, t_end,
                         n_pairs, seed, dt)


def spike_distance_monitor(spike_monitor, t_start, t_end, n_pairs=500,
                           seed=None, dt=None):
    """SPIKE-distance D_S of n_pairs random pairs of cells in a
    SpikeMonitor.

    Pairs of distinct neurons are drawn among those with at least one
    spike in [t_start, t_end) (seconds), and the profile is averaged over
    [t_start, t_end]. dt: step of the spike-time grid, optional (see the
    module notes). Returns an array with one distance per pair (NaN if
    fewer than two cells spiked).
    """
    return _random_pairs(spike_distance_pair, spike_monitor, t_start, t_end,
                         n_pairs, seed, dt)


def _t_end(result, t_end):
    if t_end is None:
        rm = result['rateE']
        t_end = float(rm.t[-1] / second) + float(rm.clock.dt / second)
    return t_end


def isi_distance(result, t_start=0.0, t_end=None, n_pairs=500, seed=42,
                 dt=None):
    """ISI-distance of random pairs per population, from the dict returned
    by run_brunel.

    t_end defaults to the end of the simulation (from the rate monitor).
    dt: step of the spike-time grid (the simulation step), optional.
    Returns (d_E, d_I); use np.nanmean to summarize.
    """
    t_end = _t_end(result, t_end)
    rng = np.random.default_rng(seed)
    d_E = isi_distance_monitor(result['spE'], t_start, t_end, n_pairs, rng,
                               dt)
    d_I = isi_distance_monitor(result['spI'], t_start, t_end, n_pairs, rng,
                               dt)
    return d_E, d_I


def spike_distance(result, t_start=0.0, t_end=None, n_pairs=500, seed=42,
                   dt=None):
    """SPIKE-distance of random pairs per population, from the dict
    returned by run_brunel.

    t_end defaults to the end of the simulation (from the rate monitor).
    dt: step of the spike-time grid (the simulation step), optional.
    Returns (d_E, d_I); use np.nanmean to summarize.
    """
    t_end = _t_end(result, t_end)
    rng = np.random.default_rng(seed)
    d_E = spike_distance_monitor(result['spE'], t_start, t_end, n_pairs, rng,
                                 dt)
    d_I = spike_distance_monitor(result['spI'], t_start, t_end, n_pairs, rng,
                                 dt)
    return d_E, d_I
