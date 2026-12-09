"""
Synchrony index chi - user guide
================================

Metric
    Normalized population variance (Hansel & Sompolinsky 1992; Golomb &
    Rinzel 1993) of N continuous single-neuron signals u_i(t):
        chi^2 = var_t[u_bar(t)] / (1/N sum_i var_t[u_i(t)]),
        u_bar(t) = 1/N sum_i u_i(t)
    chi = 1 when all neurons follow the same signal; independent neurons
    cancel in the average, so chi ~ 1/sqrt(N).

Computation
    For spikes, u_i is the spike train of neuron i filtered by the Gaussian
    kernel of pop_rate_kernel (so u_bar is the kernel rate r_h), sampled
    every dt. synchrony_index gives the same value as
    synchrony_index_signals on the array of all u_i, but builds it block
    neurons at a time, adding up sum_i u_i and sum_i var_t[u_i], so that
    the (N, n_samples) array is never stored.

Functions
    synchrony_index_signals(u)
        chi of an (N, n_samples) array of signals, e.g. membrane potentials
    synchrony_index(trains, h, dt, t_start, t_end, block=500)
        chi of a population, from its spike trains filtered with bandwidth h
    synchrony_index_voltage(t, v, t_start=0.0, t_end=None)
        chi of membrane potentials v (N, n_samples) sampled at the times t,
        over the samples in [t_start, t_end)

Example
    from sync_reg_toolbox.measures.synchrony_index import synchrony_index, \
        synchrony_index_voltage
    chi = synchrony_index(trains, h=2e-3, dt=1e-4, t_start=0.2, t_end=2.0)
    chi_v = synchrony_index_voltage(t, v, t_start=0.2)

Notes
    trains is a list of spike-time arrays, one per neuron; all of them
    count, silent ones included (u_i = 0). Times, h and dt in seconds; take
    dt as the simulation step (spikes are placed on the nearest sample).
    chi is meaningful for h between the spike jitter and the period of the
    population rhythm; there chi^2 ~ nu / f_pop + 1/N (nu / f_pop is the
    fraction of cycles in which a neuron fires). So chi stays low when
    neurons skip cycles (sparse synchrony) or fire in turn in k clusters
    (chi ~ 1/sqrt(k)), even if the population rhythm is sharp. Report h,
    and compare chi with sqrt(nu / f_pop) and 1/sqrt(N). The variances are
    taken 4h away from the edges of the window, where the kernel is cut.

    With membrane potentials there is no kernel: u_i = V_i, and N is the
    number of recorded cells, so independent cells give 1/sqrt(N_recorded).
    In a LIF network V_i holds both the input shared with the other cells
    and the cell's own reset sawtooth, so chi from V is not chi from
    spikes: it measures how much of each potential's fluctuation is common
    to the population. Leave out the start of a simulation if the initial
    potentials are drawn independently.
"""

import numpy as np
from scipy.signal import fftconvolve

from sync_reg_toolbox.helpers.signals import gaussian_kernel
from sync_reg_toolbox.helpers.trains import flatten


def synchrony_index_signals(u, block=500):
    """chi of N signals u, an array of shape (N, n_samples) on a common
    time grid. Independent signals of equal variance give chi^2 = 1/N.
    NaN if no signal varies. The signals are taken block at a time (in
    float64), so that a large float32 u is never copied whole."""
    u = np.asarray(u)
    N = u.shape[0]
    total = np.zeros(u.shape[1])             # sum_i u_i(t)
    sum_var = 0.0                            # sum_i var_t[u_i]
    for start in range(0, N, block):
        x = u[start:start + block].astype(float)
        sum_var += x.var(axis=1).sum()
        total += x.sum(axis=0)
    mean_var = sum_var / N
    if mean_var == 0:
        return np.nan
    return np.sqrt((total / N).var() / mean_var)


def synchrony_index(trains, h, dt, t_start, t_end, block=500):
    """chi of a population, with u_i(t) the spike train of neuron i in
    [t_start, t_end) filtered by the Gaussian kernel of bandwidth h (s),
    sampled every dt (s). The variances are taken over
    [t_start + 4h, t_end - 4h): near the edges the kernel is cut and every
    u_i drops, a drop shared by all cells that would count as synchrony."""
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    n_neurons = len(trains)
    n_steps = int(np.round((t_end - t_start) / dt))

    # neuron and sample of every spike, grouped by neuron
    idx, t = flatten(trains)
    n = np.round((t - t_start) / dt).astype(int)
    keep = (n >= 0) & (n < n_steps)
    idx, n = idx[keep], n[keep]

    K = gaussian_kernel(h, dt)
    half = (len(K) - 1) // 2
    inside = slice(half, n_steps - half)     # samples where the kernel is whole
    if n_steps - 2 * half < 2:
        raise ValueError("[t_start, t_end) must be longer than 8 h")

    u_sum = np.zeros(n_steps)                # sum_i u_i(t)
    var_sum = 0.0                            # sum_i var_t[u_i]
    for first in range(0, n_neurons, block):
        last = min(first + block, n_neurons)
        lo, hi = np.searchsorted(idx, [first, last])
        # spike counts of the neurons of the block at each sample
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
    """chi of membrane potentials v, shape (n_cells, n_samples), sampled at
    the times t (s), over the samples with t_start <= t < t_end (t_end=None:
    up to the end)."""
    t = np.asarray(t, dtype=float)
    keep = t >= t_start
    if t_end is not None:
        keep &= t < t_end
    if keep.sum() < 2:
        raise ValueError("fewer than 2 samples in [t_start, t_end)")
    return synchrony_index_signals(np.asarray(v, dtype=float)[:, keep])
