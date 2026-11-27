"""
Spike-time tiling coefficient (STTC) - user guide
=================================================

Metric
    Coincidence of two spike trains A and B within +-Delta, corrected for
    the coincidences expected from their firing rates (Cutts and Eglen
    2014):
        STTC = 1/2 [ (P_A - T_B) / (1 - P_A T_B) + (P_B - T_A) / (1 - P_B T_A) ]
    P_A: fraction of the spikes of A within Delta of a spike of B;
    T_A: fraction of the recording within Delta of a spike of A.
    1 = all spikes coincide, 0 = chance level, < 0 = fewer coincidences
    than chance.

Functions
    tiling_fraction(ts, delta_t, t_start, t_end)
        T_A of one train
    coincidence_fraction(ts_a, ts_b, delta_t, dt=None)
        P_A
    sttc(ts_a, ts_b, delta_t, t_start, t_end, dt=None)
        STTC of two sorted, non-empty trains
    sttc_pairs(trains, delta_t, t_start, t_end, n_pairs=500, seed=None,
               dt=None)
        STTC of random pairs of neurons of a population

Example
    from measures.STTC import sttc, sttc_pairs
    value = sttc(ts_a, ts_b, delta_t=5e-3, t_start=0.2, t_end=2.0)
    values = sttc_pairs(trains, delta_t=5e-3, t_start=0.2, t_end=2.0,
                        dt=1e-4)

Notes
    trains is a list of spike-time arrays, one per neuron. Times, delta_t
    and dt in seconds. A spike is coincident when it is at most delta_t
    from a spike of the other train, |t_a - t_b| <= delta_t. Unlike binned
    correlations, STTC does not grow with the firing rates; sweep delta_t,
    since coordination can appear only at coarser time scales.

    On a simulation grid of step dt, when delta_t is a multiple of dt many
    pairs are exactly delta_t apart, and float rounding puts their
    difference on either side of delta_t. Given dt, times are compared in
    whole steps, which is exact. Without dt, delta_t is widened by
    ROUNDING_MARGIN = 1 ns, far below any simulation step; on grid data
    both give the same result. Leave dt out for times off a grid: with dt
    they raise a ValueError.
"""

import numpy as np

from helpers.time_grid import grid_steps
from helpers.trains import active_trains, draw_pairs

ROUNDING_MARGIN = 1e-9      # s, added to delta_t when no grid is given


def tiling_fraction(ts, delta_t, t_start, t_end):
    """T_A: fraction of [t_start, t_end) within +-delta_t of the sorted
    spike times ts. Overlapping tiles count once, and tiles are cut at the
    edges of the recording."""
    covered = 2 * len(ts) * delta_t              # 2 delta_t per spike ...
    diffs = np.diff(ts)
    covered -= np.sum(2 * delta_t - diffs[diffs < 2 * delta_t])  # ... minus overlaps
    if ts[0] - t_start < delta_t:                # ... minus what lies outside
        covered -= t_start - (ts[0] - delta_t)
    if t_end - ts[-1] < delta_t:
        covered -= ts[-1] + delta_t - t_end
    return covered / (t_end - t_start)


def coincidence_fraction(ts_a, ts_b, delta_t, dt=None):
    """P_A: fraction of the spikes in ts_a with a spike of ts_b at most
    delta_t away. With dt the times are compared in whole steps,
    |k_a - k_b| <= floor(delta_t / dt); without it the window is
    delta_t + ROUNDING_MARGIN (see the module notes)."""
    if dt is None:
        a = np.asarray(ts_a, dtype=float)
        b = np.asarray(ts_b, dtype=float)
        window = delta_t + ROUNDING_MARGIN
    else:
        a, b = grid_steps(ts_a, dt), grid_steps(ts_b, dt)
        window = int(np.floor(delta_t / dt + 1e-6))   # whole steps in delta_t
    count = 0
    for spike in a:
        if np.any(np.abs(b - spike) <= window):
            count += 1
    return count / len(a)


def sttc(ts_a, ts_b, delta_t, t_start, t_end, dt=None):
    """STTC of two sorted, non-empty spike trains in [t_start, t_end)."""
    P_A = coincidence_fraction(ts_a, ts_b, delta_t, dt)
    P_B = coincidence_fraction(ts_b, ts_a, delta_t, dt)
    T_A = tiling_fraction(ts_a, delta_t, t_start, t_end)
    T_B = tiling_fraction(ts_b, delta_t, t_start, t_end)
    # a denominator vanishes only when P = T = 1, where its numerator
    # vanishes too: that term is taken as 0
    den_a = 1 - P_A * T_B
    den_b = 1 - P_B * T_A
    term_a = (P_A - T_B) / den_a if den_a != 0 else 0.0
    term_b = (P_B - T_A) / den_b if den_b != 0 else 0.0
    return 0.5 * (term_a + term_b)


def sttc_pairs(trains, delta_t, t_start, t_end, n_pairs=500, seed=None,
               dt=None):
    """STTC of n_pairs random pairs of distinct neurons that spike in
    [t_start, t_end). NaN if fewer than two neurons spike."""
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    trains = active_trains(trains, t_start, t_end, dt)
    if len(trains) < 2:
        return np.full(n_pairs, np.nan)
    return np.array([sttc(trains[a], trains[b], delta_t, t_start, t_end, dt)
                     for a, b in draw_pairs(len(trains), n_pairs, seed)])
