# Returns the synchrony index chi (normalized population variance)

"""
Synchrony index chi - user guide
================================

Metric
    Normalized population variance (Hansel & Sompolinsky 1992; Golomb &
    Rinzel 1993) of N continuous single-neuron signals u_i(t):
        chi^2 = var_t[u_bar(t)] / (1/N sum_i var_t[u_i(t)]),
        u_bar(t) = 1/N sum_i u_i(t)
    chi = 1 when all neurons follow the same signal; independent neurons
    cancel in the average and give chi ~ 1/sqrt(N).

Functions
    synchrony_index_signals(u)
        chi of an (N, n_samples) array, e.g. membrane potentials
    synchrony_index(trains, h, dt, t_start, t_end, block=500)
        chi of a population, with u_i the spike train of neuron i filtered
        by a Gaussian kernel of width h (as in pop_rate_kernel), sampled
        every dt and computed block neurons at a time
    synchrony_index_voltage(t, v, t_start=0.0, t_end=None)
        chi of membrane potentials v (N, n_samples) sampled at the times t,
        over the samples in [t_start, t_end)

Example
    from measures.synchrony_index import synchrony_index, \
        synchrony_index_voltage
    chi = synchrony_index(trains, h=2e-3, dt=1e-4, t_start=0.2, t_end=2.0)
    chi_v = synchrony_index_voltage(t, v, t_start=0.2)

Notes
    trains is a list of spike-time arrays, one per neuron. Times, h and dt
    in seconds. chi is meaningful for h between the spike jitter and the
    period of the population rhythm; there, chi^2 ~ nu / f_pop (the
    fraction of cycles in which a neuron fires) + 1/N. So chi stays low
    when neurons skip cycles (sparse synchrony) or split into clusters
    firing in turn (k clusters: chi ~ 1/sqrt(k)), even if the population
    rhythm is sharp. Report h, and compare chi with sqrt(nu / f_pop) and
    1/sqrt(N). Variances are taken 4h away from the edges of the window,
    where the kernel is cut off. Each spike is placed on the nearest sample
    of the dt grid, so take dt as the simulation step.

    With membrane potentials there is no kernel and no h: u_i = V_i, and N
    is the number of recorded cells, so the floor of independent cells is
    1/sqrt(n_recorded), not 1/sqrt(N_E). In the LIF network V_i holds both
    the input shared with the other cells and the cell's own reset
    sawtooth, so chi from V is not the chi from spikes: it measures how
    much of each cell's potential fluctuation is common to the population.
    Drop the start (t_start ~ 0.2 s): the initial potentials are drawn
    independently.
"""

import numpy as np
from scipy.signal import fftconvolve


def synchrony_index_signals(u):
    """Synchrony index chi of N continuous single-neuron signals
    (Hansel & Sompolinsky 1992; Golomb & Rinzel 1993):

        chi^2 = var_t[u_bar(t)] / (1/N sum_i var_t[u_i(t)]),

    with u_bar(t) = 1/N sum_i u_i(t) the population average.

    u : array of shape (N, n_samples), one signal per row, e.g. membrane
        potentials or filtered spike trains, on a common time grid

    chi is 1 when all neurons follow the same signal and drops toward 0
    for independent neurons, whose fluctuations cancel in the average:
    for N independent neurons with equal variance chi^2 = 1/N, so chi
    cannot go below ~1/sqrt(N) for a finite population. Returns chi
    (the square root of chi^2); NaN if no neuron varies.
    """
    u = np.asarray(u, dtype=float)
    mean_var = u.var(axis=1).mean()
    if mean_var == 0:
        return np.nan
    return np.sqrt(u.mean(axis=0).var() / mean_var)


def synchrony_index(trains, h, dt, t_start, t_end, block=500):
    """Synchrony index chi of a population, with u_i(t) the spike train of
    neuron i filtered by the Gaussian kernel
    K_h(u) = exp(-u^2 / (2 h^2)) / (sqrt(2 pi) h) of pop_rate_kernel, so
    that u_bar(t) is the kernel-smoothed population rate r_h(t).

    h  : bandwidth of the kernel (seconds): the time scale at which
         synchrony is measured (spikes closer than ~h count as synchronous)
    dt : sampling step of the u_i (seconds), e.g. the simulation step

    u_i is built from the spikes in [t_start, t_end) (seconds) on the grid
    of step dt, and the variances are taken over [t_start + 4h, t_end - 4h)
    only: near the edges the kernel is cut off and every u_i drops, a drop
    shared by all cells that would otherwise count as synchrony. All
    neurons count, silent ones included (u_i = 0): N in the formula is
    len(trains). Neurons are processed block cells at a time, so the full
    (N, n_samples) array is never stored. Returns chi (see
    synchrony_index_signals; independent neurons give ~1/sqrt(N)).
    """
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    n_neurons = len(trains)
    n_steps = int(np.round((t_end - t_start) / dt))

    idx = np.concatenate([np.full(len(ts), k) for k, ts in enumerate(trains)]
                         + [np.zeros(0, dtype=int)]).astype(int)
    t = np.concatenate([np.asarray(ts, dtype=float) for ts in trains]
                       + [np.zeros(0)])
    n = np.round((t - t_start) / dt).astype(int)
    keep = (n >= 0) & (n < n_steps)
    idx, n = idx[keep], n[keep]

    # Gaussian kernel sampled on the grid, truncated at +-4h, as in
    # pop_rate_kernel.kernel_rate
    half = int(np.ceil(4 * h / dt))
    K = np.exp(-(np.arange(-half, half + 1) * dt) ** 2 / (2 * h ** 2))
    K /= np.sqrt(2 * np.pi) * h
    # samples whose kernel lies entirely inside [t_start, t_end)
    inside = slice(half, n_steps - half)
    if n_steps - 2 * half < 2:
        raise ValueError("[t_start, t_end) must be longer than 8 h")

    u_sum = np.zeros(n_steps)              # sum_i u_i(t)
    var_sum = 0.0                          # sum_i var_t[u_i]
    for first in range(0, n_neurons, block):
        last = min(first + block, n_neurons)
        lo, hi = np.searchsorted(idx, [first, last])
        # spike counts of each cell of the block at each time step
        flat = (idx[lo:hi] - first) * n_steps + n[lo:hi]
        counts = np.bincount(flat, minlength=(last - first) * n_steps)
        counts = counts.reshape(last - first, n_steps).astype(float)
        u = fftconvolve(counts, K[None, :], axes=1)[:, half:half + n_steps]
        u = u[:, inside]
        u_sum[inside] += u.sum(axis=0)
        var_sum += u.var(axis=1).sum()

    if var_sum == 0:
        return np.nan
    u_bar = u_sum[inside] / n_neurons
    return np.sqrt(u_bar.var() / (var_sum / n_neurons))


def synchrony_index_voltage(t, v, t_start=0.0, t_end=None):
    """Synchrony index chi of membrane potentials (u_i = V_i in
    synchrony_index_signals).

    t : sample times (seconds), shape (n_samples,)
    v : membrane potentials, shape (n_cells, n_samples), one cell per row

    Only the samples with t_start <= t < t_end (seconds; t_end=None: up to
    the end) are used. N is the number of cells, so independent cells give
    ~1/sqrt(n_cells).
    """
    t = np.asarray(t, dtype=float)
    keep = t >= t_start
    if t_end is not None:
        keep &= t < t_end
    if keep.sum() < 2:
        raise ValueError("fewer than 2 samples in [t_start, t_end)")
    v = np.asarray(v, dtype=float)
    return synchrony_index_signals(v[:, keep])
