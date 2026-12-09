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
    from sync_reg_toolbox.measures.STTC import sttc, sttc_pairs
    value = sttc(ts_a, ts_b, delta_t=5e-3, t_start=0.2, t_end=2.0)
    values = sttc_pairs(trains, delta_t=5e-3, t_start=0.2, t_end=2.0,
                        dt=1e-4)

Notes
    trains is a list of spike-time arrays, one per neuron. Times, delta_t
    and dt in seconds. A spike is coincident when it is at most delta_t
    from a spike of the other train, |t_a - t_b| <= delta_t. Unlike binned
    correlations, STTC does not grow with the firing rates; sweep delta_t,
    since coordination can appear only at coarser time scales.

    When every spike of A is within delta_t of a spike of B and the tiles
    of B cover the whole recording (P_A = T_B = 1), the first term is 0/0.
    It is taken as 1, its value for P_A = 1 and any T_B < 1, as in
    Elephant. This happens when B fires at intervals shorter than 2 delta_t
    throughout the recording.

    STTC is undefined when a train has no spikes, since its P has none to
    count: sttc raises a ValueError, and sttc_pairs draws only among the
    neurons that spike in the window.

    Spike times on a simulation grid of step dt (pass dt): time is then
    counted in steps. A spike is coincident with the spikes within
    K = floor(delta_t / dt) steps of it, so its tile in T covers those
    2K + 1 steps, a width of 2 delta_t + dt. With tiles of 2 delta_t, as
    for continuous times, P would exceed T by about nu dt and independent
    trains would give an STTC of about nu dt instead of 0. Comparing whole
    steps is also exact for pairs exactly delta_t apart, where float
    rounding puts their difference on either side of delta_t. Without dt,
    time is continuous, and delta_t is widened by the margin of
    helpers/time_grid, 1e-8 delta_t. Leave dt out for times off a grid:
    with dt they raise a ValueError.
"""

import numpy as np

from sync_reg_toolbox.helpers.time_grid import (
    EDGE_TOLERANCE, first_step, grid_steps)
from sync_reg_toolbox.helpers.trains import active_trains, draw_pairs


def tiling_fraction(ts, delta_t, t_start, t_end, dt=None):
    """T_A: fraction of [t_start, t_end) within +-delta_t of the sorted
    spike times ts. Overlapping tiles count once, and tiles are cut at the
    edges of the recording. With dt, in steps: each tile covers the 2K + 1
    steps k_s - K .. k_s + K, K = floor(delta_t / dt). Computed as in the
    reference code of Cutts and Eglen (2014)."""
    if dt is None:
        covered = 2 * len(ts) * delta_t          # 2 delta_t per spike ...
        diffs = np.diff(ts)
        covered -= np.sum(2 * delta_t - diffs[diffs < 2 * delta_t])  # ... minus overlaps
        if ts[0] - t_start < delta_t:            # ... minus what lies outside
            covered -= t_start - (ts[0] - delta_t)
        if t_end - ts[-1] < delta_t:
            covered -= ts[-1] + delta_t - t_end
        return covered / (t_end - t_start)

    k = grid_steps(ts, dt)
    K = int(np.floor(delta_t / dt + EDGE_TOLERANCE))
    k0, k1 = first_step(t_start, dt), first_step(t_end, dt)   # steps k0 .. k1-1
    tile = 2 * K + 1
    covered = len(k) * tile                      # 2K + 1 steps per spike ...
    gaps = np.diff(k)
    covered -= np.sum(tile - gaps[gaps < tile])  # ... minus overlaps
    covered -= max(k0 - (k[0] - K), 0)           # ... minus what lies outside
    covered -= max(k[-1] + K + 1 - k1, 0)
    return covered / (k1 - k0)


def coincidence_fraction(ts_a, ts_b, delta_t, dt=None):
    """P_A: fraction of the spikes in ts_a with a spike of ts_b at most
    delta_t away. With dt the times are compared in whole steps,
    |k_a - k_b| <= floor(delta_t / dt); without it the window is
    delta_t (1 + EDGE_TOLERANCE) (see the module notes)."""
    if dt is None:
        a = np.asarray(ts_a, dtype=float)
        b = np.asarray(ts_b, dtype=float)
        window = delta_t * (1 + EDGE_TOLERANCE)
    else:
        a, b = grid_steps(ts_a, dt), grid_steps(ts_b, dt)
        window = int(np.floor(delta_t / dt + EDGE_TOLERANCE))  # whole steps
    count = 0
    for spike in a:
        if np.any(np.abs(b - spike) <= window):
            count += 1
    return count / len(a)


def sttc(ts_a, ts_b, delta_t, t_start, t_end, dt=None):
    """STTC of two sorted, non-empty spike trains in [t_start, t_end);
    ValueError if either is empty."""
    if len(ts_a) == 0 or len(ts_b) == 0:
        raise ValueError("spike trains must not be empty")
    P_A = coincidence_fraction(ts_a, ts_b, delta_t, dt)
    P_B = coincidence_fraction(ts_b, ts_a, delta_t, dt)
    T_A = tiling_fraction(ts_a, delta_t, t_start, t_end, dt)
    T_B = tiling_fraction(ts_b, delta_t, t_start, t_end, dt)
    # a denominator vanishes only when P = T = 1, where the term is 0/0:
    # it is taken as 1 (see the module notes)
    den_a = 1 - P_A * T_B
    den_b = 1 - P_B * T_A
    term_a = (P_A - T_B) / den_a if den_a != 0 else 1.0
    term_b = (P_B - T_A) / den_b if den_b != 0 else 1.0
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
