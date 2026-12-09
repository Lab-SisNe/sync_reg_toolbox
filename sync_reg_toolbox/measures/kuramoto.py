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
    exp(i psi_j), and R its time average over [t_start, t_end):
        rho(t) = | 1/N(t) sum_j exp(i psi_j(t)) |
        R = 1/(t_end - t_start) int rho(t) dt
    rho = 1 when all neurons are at the same point of their cycle; for
    independent neurons rho ~ sqrt(pi / (4 N)), and two equal groups half a
    cycle apart give 0.

Functions
    neuron_phase(ts, t)
        psi(t) of one neuron with spike times ts, at the times t
    kuramoto_profile(trains, dt, t_start, t_end)
        (t, rho(t)) of a population, rho sampled every dt
    kuramoto_order(trains, dt, t_start, t_end)
        R of a population

Example
    from sync_reg_toolbox.measures.kuramoto import kuramoto_order
    R = kuramoto_order(trains, dt=1e-4, t_start=0.4, t_end=1.6)  # 2 s run

Notes
    trains is a list of spike-time arrays, one per neuron. Times and dt in
    seconds. A phase at t needs a spike before t and one after it, so the
    phases are built from all the spikes in trains, also those outside
    [t_start, t_end); the window only sets where rho(t) is averaged. Before
    its first spike and from its last one a neuron has no phase and is left
    out: N(t) counts the neurons with a phase at t. (Holding the phase at 0
    there would point every such neuron the same way and fake synchrony.)

    Keep the window a few mean interspike intervals from both ends of the
    recording: just after the start, the neurons with a phase are those
    that have just fired for the first time, all near phase 0, and just
    before the end those about to fire for the last time, near 2 pi, so
    rho(t) is inflated there. For example, 1000 independent Poisson neurons
    at 10 Hz recorded for 2 s give R = 0.067 over [0.2, 2.0) s, 0.036 over
    [0.2, 1.8) s and 0.029 over [0.4, 1.6) s, against
    sqrt(pi / 4000) = 0.028. Slow neurons need wider margins.

    rho(t) is sampled at the times k dt in [t_start, t_end), and R is the
    mean of the samples where at least one neuron has a phase.

    The phase counts a neuron's own spikes, not the cycles of a population
    rhythm: neurons locked to a fast rhythm but skipping cycles at random
    (sparse synchrony) have intervals of different lengths, their phases
    drift apart, and R stays near the value of independent neurons. The
    spike-to-population PPC and PLV measure that locking. To take two
    populations as one (e.g. the E and I cells of a network), pass their
    lists of trains joined.
"""

import numpy as np


def _cycle(ts, t):
    """For sorted spike times ts and times t with ts[0] <= t < ts[-1]: the
    index m of the last spike at or before t, and the fraction
    (t - ts[m]) / (ts[m+1] - ts[m]) of that interval elapsed at t."""
    m = np.searchsorted(ts, t, side='right') - 1
    return m, (t - ts[m]) / (ts[m + 1] - ts[m])


def neuron_phase(ts, t):
    """psi(t) = 2 pi (m + (t - t_m) / (t_(m+1) - t_m)) of one neuron with
    sorted spike times ts, at the times t (s), counting m from its first
    spike (psi = 0 there). NaN for t < ts[0] or t >= ts[-1], and everywhere
    with fewer than 2 spikes."""
    ts = np.asarray(ts, dtype=float)
    t = np.asarray(t, dtype=float)
    psi = np.full(t.shape, np.nan)
    if ts.size < 2:
        return psi
    inside = (t >= ts[0]) & (t < ts[-1])
    m, x = _cycle(ts, t[inside])
    psi[inside] = 2 * np.pi * (m + x)
    return psi


def kuramoto_profile(trains, dt, t_start, t_end):
    """rho(t) of a population at the times t = k dt in [t_start, t_end),
    with N(t) the neurons that have a phase at t. Returns (t, rho), rho NaN
    where no neuron has a phase."""
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    t = np.arange(int(round(t_start / dt)), int(round(t_end / dt))) * dt

    total = np.zeros(t.size, dtype=complex)  # sum_j exp(i psi_j(t))
    count = np.zeros(t.size, dtype=int)      # N(t)
    for spikes in trains:
        spikes = np.sort(np.asarray(spikes, dtype=float))
        if spikes.size < 2:
            continue
        lo, hi = np.searchsorted(t, [spikes[0], spikes[-1]])
        if hi <= lo:
            continue
        _, x = _cycle(spikes, t[lo:hi])      # exp(i psi) = exp(2 pi i x)
        total[lo:hi] += np.exp(2j * np.pi * x)
        count[lo:hi] += 1

    rho = np.full(t.size, np.nan)
    ok = count > 0
    rho[ok] = np.abs(total[ok]) / count[ok]
    return t, rho


def kuramoto_order(trains, dt, t_start, t_end):
    """R: the mean of rho(t) over the samples in [t_start, t_end) where at
    least one neuron has a phase; NaN if none has. Choose t_start and t_end
    a few mean interspike intervals from the ends of the recording (see the
    module notes)."""
    _, rho = kuramoto_profile(trains, dt, t_start, t_end)
    rho = rho[~np.isnan(rho)]
    return rho.mean() if rho.size else np.nan
