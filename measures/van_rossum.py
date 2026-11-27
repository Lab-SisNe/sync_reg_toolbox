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

Computation
    The integral is computed exactly, in closed form, without a time grid.
    The product of two exponentials integrates to
        (1/tau) int f_A f_B dt = (1/2) sum_ij exp(-|a_i - b_j|/tau)
    over the whole time axis. After T both f decay as exp(-(t - T)/tau), so
    the part beyond T is (1/2) [f_A(T) - f_B(T)]^2, and
        d_vR^2 = (1/2) [S_AA + S_BB - 2 S_AB] - (1/2) [f_A(T) - f_B(T)]^2,
    with S_XY = sum_ij exp(-|x_i - y_j|/tau).

Functions
    filtered_train(ts, tau, t)
        f(t) of a spike train at the times t
    van_rossum(ts_a, ts_b, tau, t_end)
        d_vR of two sorted spike trains; t_end = np.inf integrates to
        infinity, as in van Rossum (2001)
    van_rossum_pairs(trains, tau, t_start, t_end, n_pairs=500, seed=None,
                     dt=None)
        d_vR of random pairs of neurons of a population

Example
    from measures.van_rossum import van_rossum_pairs
    d = van_rossum_pairs(trains, tau=10e-3, t_start=0.2, t_end=2.0)

Notes
    trains is a list of spike-time arrays, one per neuron. Times and tau in
    seconds. For tau -> 0, d_vR^2 -> (n_A + n_B)/2; for tau >> T only the
    spike counts matter. Report tau. dt (optional) is the step of the grid
    the spike times lie on; given, the window is selected in whole steps
    (see helpers/time_grid). Leave it out for times off a grid: with dt
    they raise a ValueError.
"""

import numpy as np

from helpers.trains import active_trains, draw_pairs


def filtered_train(ts, tau, t):
    """f(t) = sum_k Theta(t - t_k) exp(-(t - t_k)/tau) of the spike train
    ts at the times t (s)."""
    ts = np.asarray(ts, dtype=float)
    lag = np.subtract.outer(np.atleast_1d(t), ts)
    return np.where(lag >= 0, np.exp(-np.maximum(lag, 0) / tau), 0).sum(-1)


def van_rossum(ts_a, ts_b, tau, t_end):
    """d_vR of the sorted spike trains ts_a and ts_b, integrated up to
    T = t_end (np.inf: to infinity), in closed form (see Computation). All
    spikes must be at or before t_end; the lower limit of the integral does
    not matter as long as it is not after the first spike. Either train may
    be empty."""
    ts_a = np.asarray(ts_a, dtype=float)
    ts_b = np.asarray(ts_b, dtype=float)
    if (len(ts_a) and ts_a[-1] > t_end) or (len(ts_b) and ts_b[-1] > t_end):
        raise ValueError("all spikes must be at or before t_end")

    def S(x, y):
        return np.exp(-np.abs(np.subtract.outer(x, y)) / tau).sum()

    d2 = 0.5 * (S(ts_a, ts_a) + S(ts_b, ts_b) - 2 * S(ts_a, ts_b))
    if np.isfinite(t_end):
        tail = np.exp(-(t_end - ts_a) / tau).sum() \
            - np.exp(-(t_end - ts_b) / tau).sum()     # f_A(T) - f_B(T)
        d2 -= 0.5 * tail**2
    return np.sqrt(max(d2, 0.0))          # rounding can give d2 slightly < 0


def van_rossum_pairs(trains, tau, t_start, t_end, n_pairs=500, seed=None,
                     dt=None):
    """d_vR of n_pairs random pairs of distinct neurons that spike in
    [t_start, t_end), from their spikes there, integrated up to t_end. NaN
    if fewer than two neurons spike."""
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    trains = active_trains(trains, t_start, t_end, dt)
    if len(trains) < 2:
        return np.full(n_pairs, np.nan)
    return np.array([van_rossum(trains[a], trains[b], tau, t_end)
                     for a, b in draw_pairs(len(trains), n_pairs, seed)])
