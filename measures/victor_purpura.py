# Returns the Victor-Purpura distance of random pairs of cells

"""
Victor-Purpura distance - user guide
====================================

Metric
    Spike-train metric of Victor and Purpura (1996): the minimum total cost
    of transforming train A into train B, where inserting or deleting a
    spike costs 1 and shifting a spike by Delta t costs q |Delta t|.
    q (1/s) sets the time scale: spikes closer than ~2/q are matched by
    shifting. q = 0 gives |n_A - n_B| (only counts matter), a very large q
    gives n_A + n_B (only exact coincidences match).

Functions
    victor_purpura_pair(ts_a, ts_b, q)
        d_VP of two sorted spike trains (either may be empty)
    victor_purpura_monitor(spike_monitor, q, t_start, t_end, n_pairs=500,
                           seed=None)
        d_VP of random pairs of spiking neurons of a SpikeMonitor
    victor_purpura(result, q, t_start=0.0, t_end=None, n_pairs=500, seed=42)
        (d_E, d_I) from the dict returned by run_brunel

Example
    from measures.victor_purpura import victor_purpura
    d_E, d_I = victor_purpura(result, q=100, t_start=0.2)   # 1/q = 10 ms

Notes
    Times in seconds, q in 1/s. d_VP is a count (it grows with the number
    of spikes); report q, and compare with independent trains of the same
    rates to interpret it.
"""

import numpy as np
from brian2 import second


def victor_purpura_pair(ts_a, ts_b, q):
    """Victor-Purpura distance d_VP between two sorted spike trains (Victor
    and Purpura 1996): the minimum total cost of transforming ts_a into
    ts_b, where deleting or inserting a spike costs 1 and shifting a spike
    by Delta t costs q*|Delta t| (q in 1/s, times in s).

    Computed by dynamic programming: G[i, j], the distance between the first
    i spikes of A and the first j spikes of B, obeys
        G[i, 0] = i,  G[0, j] = j,
        G[i, j] = min(G[i-1, j] + 1,                       delete a_i
                      G[i, j-1] + 1,                       insert b_j
                      G[i-1, j-1] + q*|a_i - b_j|)         shift a_i to b_j
    and d_VP = G[n_A, n_B]. q = 0 gives |n_A - n_B|; when q*|a_i - b_j| > 2
    shifting costs more than deleting and inserting, so a very large q
    gives n_A + n_B (minus twice the number of exactly coincident spikes).
    Either train may be empty.
    """
    ts_a = np.asarray(ts_a, dtype=float)
    ts_b = np.asarray(ts_b, dtype=float)
    j = np.arange(len(ts_b) + 1)
    G = j.astype(float)                   # row i = 0: G[0, j] = j
    for i in range(1, len(ts_a) + 1):
        shift = G[:-1] + q * np.abs(ts_a[i - 1] - ts_b)
        row = np.minimum(G + 1, np.concatenate(([np.inf], shift)))
        # the insertion term chains along the row:
        # G[i, j] = min over k <= j of (row[k] + j - k)
        G = np.minimum.accumulate(row - j) + j
    return G[-1]


def victor_purpura_monitor(spike_monitor, q, t_start, t_end, n_pairs=500,
                           seed=None):
    """Victor-Purpura distance d_VP of n_pairs random pairs of cells in a
    SpikeMonitor.

    Pairs of distinct neurons are drawn among those with at least one
    spike in [t_start, t_end) (seconds); q is in 1/s. Returns an array with
    one distance per pair (NaN if fewer than two cells spiked).
    """
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    idx = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    keep = (t >= t_start) & (t < t_end)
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
        values[k] = victor_purpura_pair(trains[a], trains[b], q)
    return values


def victor_purpura(result, q, t_start=0.0, t_end=None, n_pairs=500,
                   seed=42):
    """Victor-Purpura distance of random pairs per population, from the
    dict returned by run_brunel.

    t_end defaults to the end of the simulation (from the rate monitor).
    Returns (d_E, d_I); use np.nanmean to summarize.
    """
    if t_end is None:
        rm = result['rateE']
        t_end = float(rm.t[-1] / second) + float(rm.clock.dt / second)
    rng = np.random.default_rng(seed)
    d_E = victor_purpura_monitor(result['spE'], q, t_start, t_end, n_pairs,
                                 rng)
    d_I = victor_purpura_monitor(result['spI'], q, t_start, t_end, n_pairs,
                                 rng)
    return d_E, d_I
