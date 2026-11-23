# Returns the van Rossum distance of random pairs of cells

"""
van Rossum distance - user guide
================================

Metric
    Spike-train metric of van Rossum (2001): each train is filtered with a
    causal exponential, f(t) = sum_k Theta(t - t_k) exp(-(t - t_k)/tau),
    and the distance is the normalized Euclidean distance between them:
        d_vR = sqrt( (1/tau) int_0^T [f_A(t) - f_B(t)]^2 dt )
    tau sets the time scale. One spike against an empty train gives
    sqrt(1/2); two single spikes delta apart give sqrt(1 - exp(-delta/tau)).

Functions
    filtered_train(ts, tau, t)
        f(t) of a spike train at the times t
    van_rossum_pair(ts_a, ts_b, tau, t_end)
        d_vR of two sorted spike trains, computed exactly (no time grid);
        t_end = np.inf integrates to infinity, as in van Rossum (2001)
    van_rossum_monitor(spike_monitor, tau, t_start, t_end, n_pairs=500,
                       seed=None, dt=None)
        d_vR of random pairs of spiking neurons of a SpikeMonitor
    van_rossum(result, tau, t_start=0.0, t_end=None, n_pairs=500, seed=42,
               dt=None)
        (d_E, d_I) from the dict returned by run_brunel

Example
    from measures.van_rossum import van_rossum
    d_E, d_I = van_rossum(result, tau=10e-3, t_start=0.2)

Notes
    Times and tau in seconds. For tau -> 0, d_vR^2 -> (n_A + n_B)/2; for
    tau >> T only the spike counts matter. Report tau. dt (optional) is the
    step of the grid the spike times lie on; given, the window is selected
    in whole steps (see time_grid).

    Leave dt out for spike times that are not on a grid (continuous
    times, or jittered or recorded data): with dt, such times raise a
    ValueError.
"""

import numpy as np
from brian2 import second

from time_grid import in_window


def filtered_train(ts, tau, t):
    """f(t) = sum_k Theta(t - t_k) exp(-(t - t_k)/tau): the spike train ts
    convolved with a causal exponential kernel, evaluated at the times t
    (all in seconds).
    """
    ts = np.asarray(ts, dtype=float)
    lag = np.subtract.outer(np.atleast_1d(t), ts)
    return np.where(lag >= 0, np.exp(-np.maximum(lag, 0) / tau), 0).sum(-1)


def van_rossum_pair(ts_a, ts_b, tau, t_end):
    """van Rossum distance (van Rossum 2001) between two sorted spike trains,
        d_vR = sqrt( (1/tau) int_0^T [f_A(t) - f_B(t)]^2 dt ),
    with f_i(t) = sum_k Theta(t - t_ik) exp(-(t - t_ik)/tau) and T = t_end.

    The integral runs up to T = t_end, as in the manuscript; t_end = np.inf
    integrates to infinity, as in van Rossum (2001). All spikes must be at
    or before t_end; the lower limit does not matter as long as it is not
    after the first spike, since f vanishes before it.

    Computed exactly, without a time grid. Integrating the product of two
    exponentials gives
        (1/tau) int f_A f_B dt = (1/2) sum_ij exp(-|a_i - b_j|/tau)
    over the whole line; after T both f decay as exp(-(t - T)/tau), so
        d_vR^2 = (1/2) [S_AA + S_BB - 2 S_AB] - (1/2) [f_A(T) - f_B(T)]^2,
    with S_XY = sum_ij exp(-|x_i - y_j|/tau). With this normalization one
    spike against an empty train gives sqrt(1/2) (for T = inf), and two
    single spikes delta apart give sqrt(1 - exp(-delta/tau)).
    Either train may be empty; tau and the times are in seconds.
    """
    ts_a = np.asarray(ts_a, dtype=float)
    ts_b = np.asarray(ts_b, dtype=float)
    if (len(ts_a) and ts_a[-1] > t_end) or (len(ts_b) and ts_b[-1] > t_end):
        raise ValueError("all spikes must be at or before t_end")

    def s(x, y):
        return np.exp(-np.abs(np.subtract.outer(x, y)) / tau).sum()

    d2 = 0.5 * (s(ts_a, ts_a) + s(ts_b, ts_b) - 2 * s(ts_a, ts_b))
    if np.isfinite(t_end):
        tail = np.exp(-(t_end - ts_a) / tau).sum() \
            - np.exp(-(t_end - ts_b) / tau).sum()
        d2 -= 0.5 * tail**2
    return np.sqrt(max(d2, 0.0))          # clip rounding errors below 0


def van_rossum_monitor(spike_monitor, tau, t_start, t_end, n_pairs=500,
                       seed=None, dt=None):
    """van Rossum distance d_vR of n_pairs random pairs of cells in a
    SpikeMonitor.

    Only spikes in [t_start, t_end) (seconds) are used and the integral
    runs over [t_start, t_end]; tau is in seconds. Pairs of distinct
    neurons are drawn among those with at least one spike in the interval.
    dt: step of the spike-time grid, optional (see the module notes).
    Returns an array with one distance per pair (NaN if fewer than two
    cells spiked).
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
        values[k] = van_rossum_pair(trains[a], trains[b], tau, t_end)
    return values


def van_rossum(result, tau, t_start=0.0, t_end=None, n_pairs=500, seed=42,
               dt=None):
    """van Rossum distance of random pairs per population, from the dict
    returned by run_brunel.

    t_end defaults to the end of the simulation (from the rate monitor).
    dt: step of the spike-time grid (the simulation step), optional.
    Returns (d_E, d_I); use np.nanmean to summarize.
    """
    if t_end is None:
        rm = result['rateE']
        t_end = float(rm.t[-1] / second) + float(rm.clock.dt / second)
    rng = np.random.default_rng(seed)
    d_E = van_rossum_monitor(result['spE'], tau, t_start, t_end, n_pairs, rng,
                             dt)
    d_I = van_rossum_monitor(result['spI'], tau, t_start, t_end, n_pairs, rng,
                             dt)
    return d_E, d_I
