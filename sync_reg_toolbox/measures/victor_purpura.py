"""
Victor-Purpura distance - user guide
====================================

Metric
    Spike-train metric of Victor and Purpura (1996): the minimum total cost
    of turning train A into train B, where inserting or deleting a spike
    costs 1 and shifting a spike by Delta t costs q |Delta t|. q (1/s) sets
    the time scale: spikes closer than 2/q are matched by shifting, since
    shifting them further costs more than deleting one and inserting the
    other. q = 0 gives |n_A - n_B| (only counts matter); a very large q
    gives n_A + n_B minus twice the number of exact coincidences.

Computation
    By dynamic programming: G[i, j], the distance between the first i
    spikes of A and the first j spikes of B, obeys
        G[i, 0] = i,  G[0, j] = j,
        G[i, j] = min(G[i-1, j] + 1,                 delete a_i
                      G[i, j-1] + 1,                 insert b_j
                      G[i-1, j-1] + q |a_i - b_j|)   shift a_i to b_j
    and d_VP = G[n_A, n_B].

Functions
    victor_purpura(ts_a, ts_b, q)
        d_VP of two sorted spike trains (either may be empty)
    victor_purpura_pairs(trains, q, t_start, t_end, n_pairs=500, seed=None,
                         dt=None)
        d_VP of random pairs of neurons of a population

Example
    from sync_reg_toolbox.measures.victor_purpura import victor_purpura_pairs
    d = victor_purpura_pairs(trains, q=100, t_start=0.2, t_end=2.0)

Notes
    trains is a list of spike-time arrays, one per neuron. Times in
    seconds, q in 1/s. d_VP is a count that grows with the number of
    spikes: report q, and compare with independent trains of the same
    rates. dt (optional) is the step of the grid the spike times lie on;
    given, the window is selected in whole steps (see helpers/time_grid).
    Leave it out for times off a grid: with dt they raise a ValueError.
"""

import numpy as np

from sync_reg_toolbox.helpers.trains import active_trains, draw_pairs


def victor_purpura(ts_a, ts_b, q):
    """d_VP between the sorted spike trains ts_a and ts_b (s), with shift
    cost q (1/s); either train may be empty."""
    a, b = list(ts_a), list(ts_b)
    G = np.zeros((len(a) + 1, len(b) + 1))
    G[:, 0] = np.arange(len(a) + 1)
    G[0, :] = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            G[i, j] = min(G[i - 1, j] + 1,                             # delete a_i
                          G[i, j - 1] + 1,                             # insert b_j
                          G[i - 1, j - 1] + q * abs(a[i - 1] - b[j - 1]))  # shift
    return G[len(a), len(b)]


def victor_purpura_pairs(trains, q, t_start, t_end, n_pairs=500, seed=None,
                         dt=None):
    """d_VP of n_pairs random pairs of distinct neurons that spike in
    [t_start, t_end), from their spikes there. NaN if fewer than two
    neurons spike."""
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    trains = active_trains(trains, t_start, t_end, dt)
    if len(trains) < 2:
        return np.full(n_pairs, np.nan)
    return np.array([victor_purpura(trains[a], trains[b], q)
                     for a, b in draw_pairs(len(trains), n_pairs, seed)])
