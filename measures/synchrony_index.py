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
    synchrony_index_monitor(spike_monitor, n_neurons, h, t_start, t_end,
                            block=500)
        chi of the neurons of a SpikeMonitor, with u_i the spike train of
        neuron i filtered by a Gaussian kernel of width h (as in
        pop_rate_kernel), computed block neurons at a time
    synchrony_index(result, h, t_start=0.0, t_end=None)
        (chi_E, chi_I) from the dict returned by run_brunel
    synchrony_index_voltage_monitor(state_monitor, t_start=0.0, t_end=None)
        chi of the membrane potentials recorded by a StateMonitor
    synchrony_index_voltage(result, t_start=0.0, t_end=None)
        (chi_E, chi_I) from the membrane potentials in the dict returned by
        run_brunel(..., record_v=True)

Example
    from measures.synchrony_index import synchrony_index, \
        synchrony_index_voltage
    chi_E, chi_I = synchrony_index(result, h=2e-3, t_start=0.2)
    result = run_brunel(**REGIMES['AI'], record_v=True)
    chi_vE, chi_vI = synchrony_index_voltage(result, t_start=0.2)

Notes
    Times and h in seconds. chi is meaningful for h between the spike
    jitter and the period of the population rhythm; there,
    chi^2 ~ nu / f_pop (the fraction of cycles in which a neuron fires) +
    1/N. So chi stays low when neurons skip cycles (sparse synchrony) or
    split into clusters firing in turn (k clusters: chi ~ 1/sqrt(k)), even
    if the population rhythm is sharp. Report h, and compare chi with
    sqrt(nu / f_pop) and 1/sqrt(N). Variances are taken 4h away from the
    edges of the window, where the kernel is cut off.

    With membrane potentials there is no kernel and no h: u_i = V_i, and N
    is the number of recorded cells (v_fraction of each population in
    run_brunel), so the floor of independent cells is 1/sqrt(n_recorded),
    not 1/sqrt(N_E). In the LIF network V_i holds both the input shared
    with the other cells and the cell's own reset sawtooth, so chi from V
    is not the chi from spikes: it measures how much of each cell's
    potential fluctuation is common to the population. Drop the start
    (t_start ~ 0.2 s): the initial potentials are drawn independently.
"""

import numpy as np
from brian2 import mV, second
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


def synchrony_index_monitor(spike_monitor, n_neurons, h, t_start, t_end,
                            block=500):
    """Synchrony index chi of the n_neurons cells of a SpikeMonitor, with
    u_i(t) the spike train of neuron i filtered by the Gaussian kernel
    K_h(u) = exp(-u^2 / (2 h^2)) / (sqrt(2 pi) h) of pop_rate_kernel, so
    that u_bar(t) is the kernel-smoothed population rate r_h(t).

    h : bandwidth of the kernel (seconds): the time scale at which
        synchrony is measured (spikes closer than ~h count as synchronous)

    u_i is built from the spikes in [t_start, t_end) (seconds) on the
    simulation time grid, and the variances are taken over
    [t_start + 4h, t_end - 4h) only: near the edges the kernel is cut off
    and every u_i drops, a drop shared by all cells that would otherwise
    count as synchrony. All n_neurons cells count, silent ones included
    (u_i = 0): N in the formula is the population size. Neurons are processed block cells at a time, so the full
    (N, n_samples) array is never stored. Returns chi (see
    synchrony_index_signals; independent neurons give ~1/sqrt(n_neurons)).
    """
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    dt = float(spike_monitor.clock.dt / second)
    n_steps = int(np.round((t_end - t_start) / dt))

    idx = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    n = np.round((t - t_start) / dt).astype(int)
    keep = (n >= 0) & (n < n_steps)
    idx, n = idx[keep], n[keep]
    order = np.argsort(idx, kind='stable')   # spikes grouped by neuron
    idx, n = idx[order], n[order]

    # Gaussian kernel sampled on the grid, truncated at +-4h, as in
    # pop_rate_kernel.kernel_rate_monitor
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


def synchrony_index(result, h, t_start=0.0, t_end=None):
    """Synchrony index chi of each population, from the dict returned by
    run_brunel, with spike trains filtered by a Gaussian kernel of
    bandwidth h (seconds; see synchrony_index_monitor).

    t_end defaults to the end of the simulation (from the rate monitor).
    Returns (chi_E, chi_I).
    """
    if t_end is None:
        rm = result['rateE']
        t_end = float(rm.t[-1] / second) + float(rm.clock.dt / second)
    chi_E = synchrony_index_monitor(result['spE'], result['NE'], h, t_start,
                                    t_end)
    chi_I = synchrony_index_monitor(result['spI'], result['NI'], h, t_start,
                                    t_end)
    return chi_E, chi_I


def synchrony_index_voltage_monitor(state_monitor, t_start=0.0, t_end=None):
    """Synchrony index chi of the membrane potentials v recorded by a
    StateMonitor (u_i = V_i in synchrony_index_signals), over the samples
    with t_start <= t < t_end (seconds; t_end defaults to the end of the
    recording). N is the number of recorded cells, so independent cells
    give ~1/sqrt(len(state_monitor.record)).
    """
    t = np.asarray(state_monitor.t / second)
    keep = t >= t_start
    if t_end is not None:
        keep &= t < t_end
    if keep.sum() < 2:
        raise ValueError("fewer than 2 samples in [t_start, t_end)")
    v = np.asarray(state_monitor.v / mV)
    return synchrony_index_signals(v[:, keep])


def synchrony_index_voltage(result, t_start=0.0, t_end=None):
    """Synchrony index chi of each population from the membrane potentials
    in the dict returned by run_brunel(..., record_v=True) (see
    synchrony_index_voltage_monitor). Returns (chi_E, chi_I).
    """
    if 'vE' not in result:
        raise KeyError("no membrane potentials in result: simulate with "
                       "run_brunel(..., record_v=True)")
    chi_E = synchrony_index_voltage_monitor(result['vE'], t_start, t_end)
    chi_I = synchrony_index_voltage_monitor(result['vI'], t_start, t_end)
    return chi_E, chi_I
