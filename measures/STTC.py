# Returns the spike-time tiling coefficient STTC of random pairs of cells

"""
Spike-time tiling coefficient (STTC) - user guide
=================================================

Metric
    Coincidence measure of two spike trains A and B within +-Delta that
    corrects for the coincidences expected from their firing rates (Cutts
    and Eglen 2014):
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
    sttc_pair(ts_a, ts_b, delta_t, t_start, t_end, dt=None)
        STTC of two sorted, non-empty trains
    sttc_monitor(spike_monitor, delta_t, t_start, t_end, n_pairs=500,
                 seed=None, dt=None)
        STTC of random pairs of spiking neurons of a SpikeMonitor
    sttc(result, delta_t, t_start=0.0, t_end=None, n_pairs=500, seed=42,
         dt=None)
        (sttc_E, sttc_I) from the dict returned by run_brunel

Example
    from measures.STTC import sttc
    sttc_E, sttc_I = sttc(result, delta_t=5e-3, t_start=0.2, dt=1e-4)

Notes
    Times, delta_t and dt in seconds. A spike counts as coincident when it
    is at most delta_t away from a spike of the other train,
    |t_a - t_b| <= delta_t. Unlike binned correlations, STTC does not grow
    with the firing rates; sweep delta_t, since coordination can appear
    only at coarser time scales.

    Simulators record spike times on a grid of step dt (0.1 ms by
    default in Brian 2). When delta_t is a multiple of dt, many pairs are
    exactly delta_t apart, and the float difference of their times falls
    slightly above or below delta_t depending on rounding. Pass dt to
    compare times as whole steps of dt, which is exact. Without dt, delta_t
    is widened by ROUNDING_MARGIN = 1 ns, far below any simulation step;
    on grid data both give the same result.
"""

import numpy as np
from brian2 import second

ROUNDING_MARGIN = 1e-9      # s, added to delta_t when no grid is given


def tiling_fraction(ts, delta_t, t_start, t_end):
    """T_A: fraction of [t_start, t_end) covered by ±delta_t around the
    (sorted) spikes times. Overlapping tiles are counted once and tiles are
    clipped at the recording edges.
    """
    # maximum theoretical time covered: 2*delta_t per spike
    covered = 2 * len(ts) * delta_t

    # subtract overlaps between consecutive spikes
    diffs = np.diff(ts)
    covered -= np.sum(2 * delta_t - diffs[diffs < 2 * delta_t])

    # correct for the edges of the recording
    if ts[0] - t_start < delta_t:
        covered -= t_start - (ts[0] - delta_t)
    if t_end - ts[-1] < delta_t:
        covered -= ts[-1] + delta_t - t_end

    return covered / (t_end - t_start)


def grid_steps(ts, dt):
    """Spike times as integer numbers of steps dt. Raises ValueError if a
    time is not on the grid."""
    steps = np.asarray(ts, dtype=float) / dt
    whole = np.rint(steps)
    if np.any(np.abs(steps - whole) > 1e-6):
        raise ValueError("spike times are not on the grid of step dt")
    return whole.astype(np.int64)


def coincidence_fraction(ts_a, ts_b, delta_t, dt=None):
    """P_A: fraction of spikes in ts_a within ±delta_t of any spike in
    ts_b, |t_a - t_b| <= delta_t.

    With dt, the times must lie on a grid of step dt and are compared in
    whole steps: |i_a - i_b| <= floor(delta_t / dt). Without dt, the window
    is delta_t + ROUNDING_MARGIN, so pairs exactly delta_t apart always
    count (see the module notes).
    """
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


def sttc_pair(ts_a, ts_b, delta_t, t_start, t_end, dt=None):
    """STTC (eq. 1.16) between two sorted, non-empty spike trains. dt: step
    of the grid of the spike times, if any (see coincidence_fraction)."""
    P_A = coincidence_fraction(ts_a, ts_b, delta_t, dt)
    P_B = coincidence_fraction(ts_b, ts_a, delta_t, dt)
    T_A = tiling_fraction(ts_a, delta_t, t_start, t_end)
    T_B = tiling_fraction(ts_b, delta_t, t_start, t_end)
    # the denominators vanish only when P = T = 1, where the numerator
    # also vanishes; take that term as 0
    den_a = 1 - P_A * T_B
    den_b = 1 - P_B * T_A
    term_a = (P_A - T_B) / den_a if den_a != 0 else 0.0
    term_b = (P_B - T_A) / den_b if den_b != 0 else 0.0
    return 0.5 * (term_a + term_b)


def sttc_monitor(spike_monitor, delta_t, t_start, t_end, n_pairs=500,
                 seed=None, dt=None):
    """STTC (eq. 1.16) of n_pairs random pairs of cells in a SpikeMonitor,
    according to Cutts and Eglen (2014).

    Pairs of distinct neurons are drawn among those with at least one
    spike in [t_start, t_end) (seconds); delta_t and dt (the step of the
    spike-time grid, optional) are also in seconds. Returns an array with
    one STTC value per pair (NaN if fewer than two cells spiked).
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
        values[k] = sttc_pair(trains[a], trains[b], delta_t, t_start, t_end,
                              dt)
    return values


def sttc(result, delta_t, t_start=0.0, t_end=None, n_pairs=500, seed=42,
         dt=None):
    """STTC of random pairs per population, from the dict returned by
    run_brunel.

    t_end defaults to the end of the simulation (from the rate monitor).
    dt: step of the spike-time grid (the simulation step), optional.
    Returns (sttc_E, sttc_I); use np.nanmean to summarize.
    """
    if t_end is None:
        rm = result['rateE']
        t_end = float(rm.t[-1] / second) + float(rm.clock.dt / second)
    rng = np.random.default_rng(seed)
    sttc_E = sttc_monitor(result['spE'], delta_t, t_start, t_end, n_pairs, rng,
                          dt)
    sttc_I = sttc_monitor(result['spI'], delta_t, t_start, t_end, n_pairs, rng,
                          dt)
    return sttc_E, sttc_I
