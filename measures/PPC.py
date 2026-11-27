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
    ppc_population_exact follows the definition: for each neuron it builds
    r_{-i}, filters it and takes its phase at the neuron's spikes, one
    filtering per neuron. ppc_population filters the whole rate once
    instead. Band-pass and Hilbert transform are linear, so the analytic
    signal of r_{-i} is z - z_i, with z_i(t) = sum_k h(t - t_ik) the
    contribution of neuron i and h the response of the filters to one
    spike; z_i is only needed at i's own spikes. The two differ only
    because the filtering is not exactly shift-invariant near the ends of
    the signal (zero-phase padding, FFT-based Hilbert transform); spikes
    within `edge` of the ends are left out, and the PPC values differ by
    less than 1e-6 for recordings of 20 s and about 1e-5 for 1 s.

Functions
    ppc_spikes(phases)
        PPC of one neuron from the phases of its spikes
    ppc_values(idx, phases, n_neurons)
        PPC of every neuron from the neuron index and phase of every spike
    spike_phases_population(trains, dt, t_start, t_end, freq_band,
                            exclude_self=True, edge=0.1)
        (idx, theta): neuron and phase of every spike, against the rate of
        the population (of the other neurons, by default)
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
    from measures.PSD import psd, peak_frequency
    from measures.PPC import ppc_population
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

from helpers.signals import analytic_signal
from helpers.time_grid import bins
from helpers.trains import flatten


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


# --- phases of the spikes against the population rate ------------------------

def analytic_kernel(dt, freq_band, order=4, n_max=None, tol=1e-6):
    """h: response of band-pass + Hilbert transform (as in analytic_signal)
    to one spike, a complex array of odd length 2K + 1 with h[K] at lag 0,
    cut where |h| < tol max|h|. n_max bounds its length (e.g. the length
    of the signal)."""
    K = int(round(2.0 * (1 / dt)))           # 2 s on each side, before the cut
    if n_max is not None:
        K = min(K, max(1, (n_max - 1) // 2))
    delta = np.zeros(2 * K + 1)
    delta[K] = 1.0
    h = analytic_signal(delta, dt, freq_band, order)
    big = np.flatnonzero(np.abs(h) >= tol * np.abs(h).max())
    half = max(K - big[0], big[-1] - K)
    return h[K - half:K + half + 1]


def _self_contribution(idx, n, h):
    """z_i(n_k) = sum_k' h[n_k - n_k'] over the spikes k' of the same neuron,
    at every spike k; idx and n (sample of each spike) sorted by neuron,
    then time."""
    K = (len(h) - 1) // 2
    z = np.full(len(n), h[K], dtype=complex)
    d = 1
    while d < len(n):
        lag = n[d:] - n[:-d]                 # >= 0 within a neuron
        pair = (idx[d:] == idx[:-d]) & (lag <= K)
        if not pair.any():
            break
        a = np.flatnonzero(pair)             # earlier spike a, later a + d
        np.add.at(z, a, h[K - lag[a]])
        np.add.at(z, a + d, h[K + lag[a]])
        d += 1
    return z


def _steps(dt, t_start, t_end, edge):
    """First sample k0, number of samples and edge in samples of
    [t_start, t_end)."""
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    if t_end - t_start <= 2 * edge:
        raise ValueError("[t_start, t_end) is shorter than 2 * edge")
    k0 = int(round(t_start / dt))
    return k0, int(round(t_end / dt)) - k0, int(round(edge / dt))


def _prepare(trains, dt, t_start, t_end, freq_band, exclude_self, edge,
             order):
    """Every spike in [t_start, t_end), sorted by neuron, then time: its
    neuron idx, its sample n from t_start, the analytic signal z of the
    spike counts there (minus the neuron's own contribution with
    exclude_self), the kernel h (None without exclude_self), and the mask
    keep of the spikes farther than edge from both ends."""
    k0, n_steps, e = _steps(dt, t_start, t_end, edge)
    idx, t = flatten(trains)
    n = bins(t, 0.0, dt) - k0                # sample of each spike from t_start
    inside = (n >= 0) & (n < n_steps)
    idx, n = idx[inside], n[inside]
    order_ = np.lexsort((n, idx))
    idx, n = idx[order_], n[order_]

    counts = np.bincount(n, minlength=n_steps).astype(float)
    z = analytic_signal(counts, dt, freq_band, order)[n]
    h = None
    if exclude_self:
        h = analytic_kernel(dt, freq_band, order, n_max=n_steps)
        z = z - _self_contribution(idx, n, h)
    keep = (n >= e) & (n < n_steps - e)
    return idx, n, z, h, keep


def spike_phases_population(trains, dt, t_start, t_end, freq_band,
                            exclude_self=True, edge=0.1, order=4):
    """Neuron index and phase theta (in (-pi, pi], 0 = peak of the filtered
    rate) of every spike in [t_start + edge, t_end - edge), against the
    rate of the population binned at dt and band-passed in freq_band (Hz):
    of the other neurons with exclude_self, of all of them without it.
    Returns (idx, theta), sorted by neuron, then time."""
    idx, _, z, _, keep = _prepare(trains, dt, t_start, t_end, freq_band,
                                  exclude_self, edge, order)
    return idx[keep], np.angle(z[keep])


def ppc_population(trains, dt, t_start, t_end, freq_band, exclude_self=True,
                   edge=0.1, order=4):
    """PPC of every neuron, against the phase of the rate of the other
    neurons (see spike_phases_population). NaN with fewer than 2 spikes."""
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
    spike_phases_population); with exclude_pair, the rate of the other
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
