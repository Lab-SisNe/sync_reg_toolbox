# Returns the Kuramoto order parameter of a population, with the phase of
# each neuron interpolated linearly between its spikes

"""
Kuramoto order parameter - user guide
=====================================

Metric
    Phase synchrony of N neurons (Kuramoto 1984), with the phase of each
    neuron built from its own spikes: it grows by 2 pi from one spike to
    the next, linearly in between (Pikovsky, Rosenblum & Kurths 2001).
    With t_j,m the m-th spike of neuron j,
        psi_j(t) = 2 pi (m + (t - t_j,m) / (t_j,m+1 - t_j,m)),
                   t_j,m <= t < t_j,m+1
    The order parameter is the length of the mean of the arrows
    exp(i psi_j), and R its time average over the window [t_start, t_end):
        rho(t) = | 1/N(t) sum_j exp(i psi_j(t)) |
        R = 1/(t_end - t_start) int rho(t) dt
    rho = 1 when all neurons are at the same point of their cycle. For
    independent neurons the arrows point in random directions, and
    rho ~ sqrt(pi / (4 N)); two equal groups half a cycle apart give 0.

Functions
    spike_phase(ts, t)
        psi(t) of one neuron with spike times ts, at the times t (NaN
        before its first and from its last spike)
    kuramoto_profile_monitor(spike_monitor, dt, t_start, t_end)
        (t, rho(t)), rho sampled every dt, from a SpikeMonitor
    kuramoto_order_monitor(spike_monitor, dt, t_start, t_end)
        R of the neurons of a SpikeMonitor
    kuramoto_order(result, t_start=0.0, t_end=None)
        (R_E, R_I) from the dict returned by run_brunel

Example
    from measures.kuramoto import kuramoto_order
    R_E, R_I = kuramoto_order(result, t_start=0.4, t_end=1.6)   # 2 s run

Notes
    Times and dt in seconds. The phase of a neuron at t needs one of its
    spikes before t and one after it, so the phases are built from every
    spike of the monitor, also those outside [t_start, t_end): the window
    only sets the times at which rho(t) is averaged. Before its first
    spike and from its last one a neuron has no phase, and it is left out
    of rho(t): N(t) counts the neurons with a phase at t, and neurons with
    fewer than 2 spikes never count. (A phase held at 0 there would point
    every neuron that has not fired yet, or has fired for the last time, in
    the same direction, and fake synchrony.)

    Keep the window a few mean interspike intervals away from both ends of
    the recording. Just after its start, the neurons with a phase are the
    ones that have just fired for the first time, all at phases near 0;
    just before its end, the ones about to fire for the last time, near
    2 pi. rho(t) is inflated there over a few intervals. For example, 1000
    independent Poisson neurons at 10 Hz recorded for 2 s give R = 0.067
    over [0.2, 2.0) s, 0.036 over [0.2, 1.8) s and 0.029 over [0.4, 1.6) s,
    against sqrt(pi / 4000) = 0.028 away from the ends. Slow neurons need
    wider margins.

    rho(t) is sampled at the times k dt in [t_start, t_end), and R is the
    mean of the samples where at least one neuron has a phase. With dt the
    simulation step, spike times on the grid fall on samples; any dt works.

    Each neuron's phase counts its own spikes, not the cycles of a
    population rhythm. Neurons locked to a fast rhythm but skipping cycles
    at random (sparse synchrony) have intervals of different lengths, so
    their phases drift apart and R stays near the value of independent
    neurons; the spike-to-population PPC or PLV (PPC.py, PLV.py) measure
    that locking. For the whole network as one population, pass
    PLV.network_spikes(result) to kuramoto_order_monitor.
"""

import numpy as np
from brian2 import second


def _cycle(ts, t):
    """For sorted spike times ts and times t with ts[0] <= t < ts[-1]: the
    index m of the last spike at or before t and the fraction
    x = (t - ts[m]) / (ts[m+1] - ts[m]) of that interval elapsed at t."""
    m = np.searchsorted(ts, t, side='right') - 1
    return m, (t - ts[m]) / (ts[m + 1] - ts[m])


def spike_phase(ts, t):
    """psi(t) = 2 pi (m + (t - t_m) / (t_(m+1) - t_m)) of one neuron with
    sorted spike times ts, at the times t (seconds); m counts from the first
    spike (psi = 0 there). NaN for t < ts[0] or t >= ts[-1], and everywhere
    if there are fewer than 2 spikes.
    """
    ts = np.asarray(ts, dtype=float)
    t = np.asarray(t, dtype=float)
    psi = np.full(t.shape, np.nan)
    if ts.size < 2:
        return psi
    inside = (t >= ts[0]) & (t < ts[-1])
    m, x = _cycle(ts, t[inside])
    psi[inside] = 2 * np.pi * (m + x)
    return psi


def kuramoto_profile_monitor(spike_monitor, dt, t_start, t_end):
    """rho(t) = |1/N(t) sum_j exp(i psi_j(t))| of the neurons of a
    SpikeMonitor, at the times t = k dt in [t_start, t_end) (seconds).

    psi_j is the phase of neuron j from all its spikes (spike_phase); the
    sum runs over the N(t) neurons with a phase at t. Returns (t, rho),
    rho NaN where no neuron has a phase.
    """
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    t = np.arange(int(round(t_start / dt)), int(round(t_end / dt))) * dt

    idx = np.asarray(spike_monitor.i)
    ts = np.asarray(spike_monitor.t / second)
    order = np.lexsort((ts, idx))           # by neuron, then time
    idx, ts = idx[order], ts[order]

    total = np.zeros(t.size, dtype=complex)  # sum_j exp(i psi_j(t))
    count = np.zeros(t.size, dtype=int)      # N(t)
    bounds = np.flatnonzero(np.diff(idx)) + 1
    for spikes in np.split(ts, bounds):
        if spikes.size < 2:
            continue
        # samples with spikes[0] <= t < spikes[-1]
        lo, hi = np.searchsorted(t, [spikes[0], spikes[-1]])
        if hi <= lo:
            continue
        _, x = _cycle(spikes, t[lo:hi])
        total[lo:hi] += np.exp(2j * np.pi * x)
        count[lo:hi] += 1

    rho = np.full(t.size, np.nan)
    ok = count > 0
    rho[ok] = np.abs(total[ok]) / count[ok]
    return t, rho


def kuramoto_order_monitor(spike_monitor, dt, t_start, t_end):
    """Time-averaged order parameter R of the neurons of a SpikeMonitor:
    the mean of rho(t) (kuramoto_profile_monitor) over the samples in
    [t_start, t_end) where at least one neuron has a phase. NaN if none has.
    """
    _, rho = kuramoto_profile_monitor(spike_monitor, dt, t_start, t_end)
    rho = rho[~np.isnan(rho)]
    return rho.mean() if rho.size else np.nan


def kuramoto_order(result, t_start=0.0, t_end=None):
    """Time-averaged Kuramoto order parameter R of each population, from
    the dict returned by run_brunel, with rho(t) sampled at the simulation
    step. t_end defaults to the end of the simulation (from the rate
    monitor); rho(t) is inflated within a few mean interspike intervals of
    both ends of the recording (see the module notes), so choose t_start
    and t_end that leave that margin. Returns (R_E, R_I).
    """
    rm = result['rateE']
    dt = float(rm.clock.dt / second)
    if t_end is None:
        t_end = float(rm.t[-1] / second) + dt
    R_E = kuramoto_order_monitor(result['spE'], dt, t_start, t_end)
    R_I = kuramoto_order_monitor(result['spI'], dt, t_start, t_end)
    return R_E, R_I
