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

Computation on the simulation grid
    When the spikes lie on a grid of step dt, f is known exactly between
    grid points: after step j it decays from its value f_j there, so
        d_vR^2 = (1 - a^2)/2 sum_j (f_A,j - f_B,j)^2,   a = exp(-dt/tau),
    with f_j = a f_(j-1) + (spikes at step j), a recursive filter
    (scipy.signal.lfilter). This is exact, not a Riemann sum, so it holds
    for tau down to dt, and it equals van_rossum(..., t_end). It costs
    O(steps) instead of O(n_A n_B), which matters at high rates.

Shift-normalized distance
    The raw distance grows with the spike counts. van_rossum_shift_pairs
    also returns, for every pair, the mean distance after shifting train B
    circularly within [t_start, t_end) by n_shifts random whole-step
    intervals, uniform in [min_shift, T - min_shift]. The shift keeps the
    rate and the spike-time statistics of each train (its own regularity
    or periodicity) but destroys their alignment, including the one that
    comes from a shared rhythm: d_vR / d_shift = 1 means no more aligned
    than chance, < 1 aligned, > 1 less aligned than chance. The shifted
    trains are filtered exactly too (the trace is rolled and the spikes
    that wrap around the end are corrected for in closed form).

Functions
    filtered_train(ts, tau, t)
        f(t) of a spike train at the times t
    van_rossum(ts_a, ts_b, tau, t_end)
        d_vR of two sorted spike trains; t_end = np.inf integrates to
        infinity, as in van Rossum (2001)
    van_rossum_pairs(trains, tau, t_start, t_end, n_pairs=500, seed=None,
                     dt=None)
        d_vR of random pairs of neurons of a population
    grid_filtered(ts, tau, t_start, t_end, dt)
        f_j of a spike train on the grid steps of [t_start, t_end)
    van_rossum_shift_pairs(trains, taus, t_start, t_end, dt, n_pairs=500,
                           seed=None, n_shifts=10, min_shift=50e-3)
        d_vR and d_shift of random pairs, at every tau in taus (grid times
        only); the pairs are those of van_rossum_pairs and sttc_pairs with
        the same seed

Example
    from sync_reg_toolbox.measures.van_rossum import (
        van_rossum_pairs, van_rossum_shift_pairs)
    d = van_rossum_pairs(trains, tau=10e-3, t_start=0.2, t_end=2.0)
    r = van_rossum_shift_pairs(trains, [1e-3, 10e-3], 0.2, 2.0, dt=1e-4)
    ratio = r['d'] / r['d_shift']          # (n_pairs, n_taus)

    Elephant's van_rossum_distance is sqrt(2) times d_vR, integrated to
    infinity (t_end = np.inf here).

Notes
    trains is a list of spike-time arrays, one per neuron. Times and tau in
    seconds. For tau -> 0, d_vR^2 -> (n_A + n_B)/2; for tau >> T only the
    spike counts matter. Report tau. dt (optional) is the step of the grid
    the spike times lie on; given, the window is selected in whole steps
    (see helpers/time_grid). Leave it out for times off a grid: with dt
    they raise a ValueError.
"""

import numpy as np
from scipy.signal import lfilter

from sync_reg_toolbox.helpers.time_grid import first_step, grid_steps
from sync_reg_toolbox.helpers.trains import active_trains, draw_pairs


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


def grid_filtered(ts, tau, t_start, t_end, dt):
    """f_j of the spike train ts on the grid steps k0 .. k1-1 of
    [t_start, t_end), k0 = first_step(t_start), k1 = first_step(t_end): the
    filtered train just after step j, spikes outside the window left out
    (see Computation on the simulation grid)."""
    k0, k1 = first_step(t_start, dt), first_step(t_end, dt)
    k = grid_steps(ts, dt) - k0
    k = k[(k >= 0) & (k < k1 - k0)]
    counts = np.bincount(k, minlength=k1 - k0).astype(float)
    return lfilter([1.0], [1.0, -np.exp(-dt / tau)], counts)


def _shifted_filtered(f, shifts, powers):
    """Exact filtered traces, one row per shift s, of the train whose
    filtered trace is f after shifting it circularly by s steps (spike at
    step k moved to (k + s) mod L). powers[n] = a^n, n = 0 .. L. Rolling f
    misses the decay of the spikes that wrap around the end; it is added
    (j >= s) or removed (j < s) in closed form."""
    L = len(f)
    s = np.asarray(shifts)[:, None]
    j = np.arange(L)[None, :]
    m = (j - s) % L
    wrapped = f[L - 1] - powers[s] * f[L - 1 - s]    # sum of a^(L-1-k), k >= L-s
    after = j >= s
    corr = np.where(after, powers[m + 1] * wrapped,
                    -powers[j + 1] * f[L - 1 - s])
    return f[m] + corr


def van_rossum_shift_pairs(trains, taus, t_start, t_end, dt, n_pairs=500,
                           seed=None, n_shifts=10, min_shift=50e-3):
    """d_vR and the shift-normalizing distance of n_pairs random pairs of
    distinct neurons that spike in [t_start, t_end), at every tau in taus,
    integrated from t_start to t_end, for spike times on the grid of step
    dt. Returns a dict with
        d        (n_pairs, n_taus) d_vR
        d_shift  (n_pairs, n_taus) mean d_vR over n_shifts circular shifts
                 of train B, uniform in whole steps in
                 [min_shift, T - min_shift] (same shifts at every tau)
        pairs    (n_pairs, 2) indices of the pairs in
                 active_trains(trains, t_start, t_end, dt)
        taus
    The pairs are those of sttc_pairs and van_rossum_pairs for the same
    trains, window and seed. NaN if fewer than two neurons spike."""
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    if np.any(taus <= 0):
        raise ValueError("tau must be positive")
    trains = active_trains(trains, t_start, t_end, dt)
    nan = np.full((n_pairs, len(taus)), np.nan)
    if len(trains) < 2:
        return dict(d=nan, d_shift=nan.copy(),
                    pairs=np.zeros((0, 2), dtype=int), taus=taus)

    k0, k1 = first_step(t_start, dt), first_step(t_end, dt)
    L = k1 - k0
    s_min = int(np.ceil(min_shift / dt - 1e-8))
    if s_min < 1 or L - s_min < s_min:
        raise ValueError("need 0 < min_shift <= T/2")
    pairs = np.array(list(draw_pairs(len(trains), n_pairs, seed)))
    rng = np.random.default_rng(None if seed is None else [seed, 1])
    shifts = rng.integers(s_min, L - s_min + 1, size=(n_pairs, n_shifts))

    n = np.arange(L + 1)
    powers = [np.exp(-n * dt / tau) for tau in taus]
    weight = -np.expm1(-2 * dt / taus) / 2           # (1 - a^2)/2
    d, d_shift = nan.copy(), nan.copy()
    for i, (a, b) in enumerate(pairs):
        for t, tau in enumerate(taus):
            f_a = grid_filtered(trains[a], tau, t_start, t_end, dt)
            f_b = grid_filtered(trains[b], tau, t_start, t_end, dt)
            d[i, t] = np.sqrt(weight[t] * np.sum((f_a - f_b)**2))
            g_b = _shifted_filtered(f_b, shifts[i], powers[t])
            d_shift[i, t] = np.mean(
                np.sqrt(weight[t] * np.sum((f_a - g_b)**2, axis=1)))
    return dict(d=d, d_shift=d_shift, pairs=pairs, taus=taus)
