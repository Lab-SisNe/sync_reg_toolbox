"""
Pairwise phase consistency (PPC) - user guide
=============================================

Metric
    How consistent the phases theta_k of a neuron's M spikes are, measured
    on pairs of spikes (Vinck et al. 2010, NeuroImage 51:112): the mean
    cosine of the angle between every pair,
        PPC = 2 / (M (M - 1)) sum_{j<k} cos(theta_j - theta_k)
            = (|sum_k exp(i theta_k)|^2 - M) / (M (M - 1)).
    Its expected value is the squared PLV of the underlying phase
    distribution, whatever M: 0 for unlocked spikes even with few of them,
    where the sample PLV is about sqrt(pi / 4M). It ranges from -1 to 1,
    and an estimate can be slightly negative.

    Spike-spike version, between neurons i and j: the mean cosine over all
    M_i M_j pairs of one spike of i and one of j, which is the estimator
    PPC_1 of Vinck et al. (2012, J Comput Neurosci 33:53) with the two
    neurons in place of two trials,
        PPC_ij = Re(S_i conj(S_j)) / (M_i M_j),   S_i = sum_k exp(i theta_ik).
    Its expected value is PLV_i PLV_j cos(phi_i - phi_j), with phi the
    preferred phases: high when both neurons lock at the same phase,
    negative when they fire in opposite phases.

    theta_k is the phase of the population rate at the spike, from its
    analytic signal after band-pass around the rhythm (0 = peak of the
    filtered rate). A neuron's own spikes are part of the rate and pull its
    phase towards themselves, which gives a positive PPC even with no
    rhythm, so they are left out: theta_k is the phase of r_{-i}(t), the
    rate of the other neurons.

Computation
    ppc_population takes the spike phases of PLV.spike_phases_population,
    which filters the whole rate once and subtracts the contribution of
    each neuron (see PLV.py). ppc_population_exact follows the definition:
    for each neuron it builds r_{-i}, filters it and takes its phase at the
    neuron's spikes, one filtering per neuron. The two differ only because
    the filtering is not exactly shift-invariant near the ends of the
    signal (zero-phase padding, FFT-based Hilbert transform); spikes within
    `edge` of the ends are left out, and the PPC values differ by less than
    1e-6 for recordings of 20 s and about 1e-5 for 1 s.

Functions
    ppc_spikes(phases)
        PPC of one neuron from the phases of its spikes
    ppc_values(idx, phases, n_neurons)
        PPC of every neuron from the neuron index and phase of every spike
    ppc_population(trains, dt, t_start, t_end, freq_band,
                   exclude_self=True, edge=0.1)
        PPC of every neuron of a population
    ppc_population_exact(trains, dt, t_start, t_end, freq_band, edge=0.1)
        the same, computed from the definition (see Computation)
    ppc_pair(phases_i, phases_j)
        spike-spike PPC_ij of two neurons from the phases of their spikes
    ppc_pairs(trains, dt, t_start, t_end, freq_band, pairs=None,
              n_pairs=1000, seed=None, exclude_pair=True, edge=0.1)
        (pairs, PPC_ij), both neurons of a pair left out of the rate
    random_pairs(n_neurons, n_pairs, seed=None)
        distinct random pairs i < j

Example
    from sync_reg_toolbox.measures.PSD import psd, peak_frequency
    from sync_reg_toolbox.measures.PPC import ppc_population
    f, S = psd(rate, dt=1e-4, segment_length=0.4)
    f_peak = peak_frequency(f, S, 20, 300)
    ppc_i = ppc_population(trains, dt=1e-4, t_start=0.2, t_end=2.0,
                           freq_band=(f_peak - 10, f_peak + 10))

Notes
    trains is a list of spike-time arrays, one per neuron. Times in
    seconds, frequencies in Hz. The rate is built from the spikes of
    trains, binned at dt (take the simulation step). Choose a narrow
    freq_band around f_peak of the rate: the phase of a broadband signal is
    mostly noise. Spikes closer than edge to either end of
    [t_start, t_end) are not used (filter edge effects), but still count
    in the rate. The PPC is unbiased but not less noisy with few spikes.
    PPC values are squared-PLV-like: PPC = 0.1 is a PLV of about 0.3.
"""

import numpy as np

from sync_reg_toolbox.helpers.signals import analytic_signal
from sync_reg_toolbox.helpers.time_grid import bins
from sync_reg_toolbox.measures.PLV import (
    _prepare, _steps, spike_phases_population)


# --- PPC from phases ----------------------------------------------------------

def ppc_spikes(phases):
    """PPC = (|sum_k exp(i theta_k)|^2 - M) / (M (M - 1)) of the M spike
    phases of one neuron; NaN with fewer than 2 spikes."""
    phases = np.asarray(phases, dtype=float)
    M = phases.size
    if M < 2:
        return np.nan
    s = np.abs(np.sum(np.exp(1j * phases))) ** 2
    return (s - M) / (M * (M - 1))


def ppc_values(idx, phases, n_neurons):
    """PPC of every neuron 0 .. n_neurons-1 from the neuron index idx and
    the phase of every spike (in any order); NaN with fewer than 2
    spikes."""
    idx = np.asarray(idx, dtype=int)
    phases = np.asarray(phases, dtype=float)
    M = np.bincount(idx, minlength=n_neurons).astype(float)
    C = np.bincount(idx, weights=np.cos(phases), minlength=n_neurons)
    S = np.bincount(idx, weights=np.sin(phases), minlength=n_neurons)
    out = np.full(n_neurons, np.nan)
    ok = M >= 2
    out[ok] = (C[ok] ** 2 + S[ok] ** 2 - M[ok]) / (M[ok] * (M[ok] - 1))
    return out


# --- PPC against the population rate ----------------------------------------

def ppc_population(trains, dt, t_start, t_end, freq_band, exclude_self=True,
                   edge=0.1, order=4):
    """PPC of every neuron, against the phase of the rate of the other
    neurons (see PLV.spike_phases_population). NaN with fewer than 2
    spikes."""
    idx, theta = spike_phases_population(trains, dt, t_start, t_end,
                                         freq_band, exclude_self, edge, order)
    return ppc_values(idx, theta, len(trains))


def ppc_population_exact(trains, dt, t_start, t_end, freq_band, edge=0.1,
                         order=4):
    """PPC of every neuron from the definition: for each neuron i, the rate
    of the other neurons r_{-i} is band-passed in freq_band and its phase
    taken at i's spikes in [t_start + edge, t_end - edge). Gives the values
    of ppc_population up to filter edge effects (see Computation), with one
    filtering per neuron."""
    k0, n_steps, e = _steps(dt, t_start, t_end, edge)
    steps = []                               # sample of each spike, per neuron
    for ts in trains:
        n = bins(ts, 0.0, dt) - k0
        steps.append(n[(n >= 0) & (n < n_steps)])
    counts = np.zeros(n_steps)               # spikes of all neurons per sample
    for n in steps:
        np.add.at(counts, n, 1)

    values = np.full(len(trains), np.nan)
    for i, n in enumerate(steps):
        others = counts - np.bincount(n, minlength=n_steps)  # r_{-i}, in counts
        phase = np.angle(analytic_signal(others, dt, freq_band, order))
        values[i] = ppc_spikes(phase[n[(n >= e) & (n < n_steps - e)]])
    return values


# --- spike-spike: pairs of neurons ------------------------------------------

def ppc_pair(phases_i, phases_j):
    """PPC_ij = Re(S_i conj(S_j)) / (M_i M_j), S = sum_k exp(i theta_k), of
    the spike phases of two neurons; NaN if either has no spikes."""
    a = np.asarray(phases_i, dtype=float)
    b = np.asarray(phases_j, dtype=float)
    if a.size == 0 or b.size == 0:
        return np.nan
    return np.real(np.sum(np.exp(1j * a)) * np.conj(np.sum(np.exp(1j * b)))) \
        / (a.size * b.size)


def _cross_contribution(n_target, n_source, h):
    """sum_l h[n_target_k - n_source_l] over the source spikes l, at every
    target spike k: the source neuron's part of z at the target's
    spikes."""
    K = (len(h) - 1) // 2
    lag = n_target[:, None] - n_source[None, :]
    near = np.abs(lag) <= K
    return np.where(near, h[K + np.clip(lag, -K, K)], 0).sum(axis=1)


def random_pairs(n_neurons, n_pairs, seed=None):
    """n_pairs distinct random pairs (i, j), i < j, of 0 .. n_neurons-1."""
    rng = np.random.default_rng(seed)
    n_max = n_neurons * (n_neurons - 1) // 2
    if n_pairs > n_max:
        raise ValueError(f"there are only {n_max} pairs")
    found = set()
    while len(found) < n_pairs:
        i, j = rng.choice(n_neurons, size=2, replace=False)
        found.add((min(i, j), max(i, j)))
    return np.array(sorted(found), dtype=int).reshape(-1, 2)


def ppc_pairs(trains, dt, t_start, t_end, freq_band, pairs=None, n_pairs=1000,
              seed=None, exclude_pair=True, edge=0.1, order=4):
    """PPC_ij of pairs of neurons (i, j), indexed as in trains, from the
    phases of their spikes in the population rate (as in
    PLV.spike_phases_population); with exclude_pair, the rate of the other
    neurons, r_{-i,-j}.

    pairs : array of shape (n_pairs, 2), i != j; None draws n_pairs random
            pairs (random_pairs, with seed)

    Returns (pairs, values); NaN where i or j has no spike in
    [t_start + edge, t_end - edge).
    """
    if pairs is None:
        pairs = random_pairs(len(trains), n_pairs, seed)
    pairs = np.atleast_2d(np.asarray(pairs, dtype=int))
    if np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError("the two neurons of a pair must differ")
    idx, n, z, h, keep = _prepare(trains, dt, t_start, t_end, freq_band,
                                  exclude_pair, edge, order)
    starts = np.searchsorted(idx, np.arange(len(trains) + 1))

    values = np.full(len(pairs), np.nan)
    for p, (i, j) in enumerate(pairs):
        si, sj = slice(starts[i], starts[i + 1]), slice(starts[j], starts[j + 1])
        ki, kj = keep[si], keep[sj]
        if not ki.any() or not kj.any():
            continue
        zi, zj = z[si], z[sj]
        if exclude_pair:
            zi = zi - _cross_contribution(n[si], n[sj], h)
            zj = zj - _cross_contribution(n[sj], n[si], h)
        values[p] = ppc_pair(np.angle(zi[ki]), np.angle(zj[kj]))
    return pairs, values
