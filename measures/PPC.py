# Returns the pairwise phase consistency PPC (Vinck et al. 2010) of each
# cell's spikes to the phase of the population signal, with the cell's own
# spikes left out of that signal

"""
Pairwise phase consistency (PPC) - user guide
=============================================

Metric
    How consistent the phases of a neuron's spikes are, measured on pairs
    of spikes instead of on their average arrow (Vinck et al. 2010,
    NeuroImage 51:112, eq. 14). For the M_i spike phases theta_k of
    neuron i, the PPC is the mean cosine of the angle between every pair:
        PPC_i = 2 / (M_i (M_i - 1)) sum_{j<k} cos(theta_j - theta_k)
              = (|sum_k exp(i theta_k)|^2 - M_i) / (M_i (M_i - 1))
    Its expected value is the squared population PLV, whatever M_i:
    E[PPC] = PLV^2, so it is 0 for unlocked spikes even with few of them
    (the sample PLV is ~ sqrt(pi / 4M) instead, see PLV.py). It ranges from
    -1 to 1; a sample estimate can be slightly negative.

    Spike-spike version, between neurons i and j: the mean cosine over all
    M_i M_j pairs of one spike of i and one spike of j,
        PPC_ij = Re(S_i conj(S_j)) / (M_i M_j),  S_i = sum_k exp(i theta_ik)
    Its expected value is PLV_i PLV_j cos(phi_i - phi_j), with phi the
    neurons' preferred phases: high when both are locked AT THE SAME phase,
    negative when they fire in opposite phases. No pair has the same spike
    twice, so no correction is needed and it is unbiased too.

    The phase theta_k is the phase of the population rate at the spike,
    from the analytic signal of r(t) band-passed around the rhythm (eq.
    z(t) in PLV.py; 0 = peak of the filtered rate). Neuron i's own spikes
    are part of r(t), so they pull its phase towards themselves and give
    a positive PPC even with no rhythm; here they are removed: theta_k is
    the phase of r_{-i}(t), the rate of the other neurons. Filtering and
    Hilbert transform are linear, so z_{-i} = z - z_i, where z_i(t) =
    sum_k' h(t - t_k') is neuron i's own contribution and h the impulse
    response of band-pass + Hilbert; only z_i at i's own spikes is needed.

Functions
    analytic_signal(x, fs, freq_band)
        z(t) of a signal after band-pass, e.g. the population rate
    ppc_spikes(phases)
        PPC of one neuron from its spike phases (NaN if fewer than 2)
    ppc_values(idx, phases, n_neurons)
        PPC_i of every neuron from all spikes' neuron indices and phases
    spike_phases_monitor(spike_monitor, n_neurons, dt, t_start, t_end,
                         freq_band, exclude_self=True, edge=0.1)
        (idx, theta): neuron and phase of every spike in the window, against
        the rate of the neurons of the monitor (the others, by default)
    ppc_monitor(spike_monitor, n_neurons, dt, t_start, t_end, freq_band,
                exclude_self=True, edge=0.1)
        PPC_i of every neuron of a SpikeMonitor
    ppc(result, freq_band, t_start=0.0, t_end=None, exclude_self=True,
        edge=0.1)
        PPC_i of every neuron of the network (E then I) against the rate of
        the rest of the network, from run_brunel's dict
    network_spike_phases(result, freq_band, ...)
        (idx, theta) for the whole network, e.g. for phase histograms
    ppc_pair(phases_i, phases_j)
        spike-spike PPC_ij of two neurons from their spike phases
    ppc_pairs_monitor(spike_monitor, n_neurons, dt, t_start, t_end,
                      freq_band, pairs, exclude_pair=True, edge=0.1)
        PPC_ij of given pairs, both neurons left out of the rate
    ppc_pairs(result, freq_band, pairs=None, n_pairs=1000, seed=None, ...)
        (pairs, PPC_ij) for pairs of the network (random by default)
    random_pairs(n_neurons, n_pairs, seed=None)
        distinct random pairs i < j

Example
    from measures.PSD import psd, peak_frequency
    from measures.PPC import ppc
    f, S = psd(rate, dt=1e-4, segment_length=0.4)
    f_peak = peak_frequency(f, S, 20, 300)
    ppc_i = ppc(result, freq_band=(f_peak - 10, f_peak + 10), t_start=0.2)

Notes
    Times in seconds, frequencies in Hz. Choose a narrow freq_band around
    f_peak of the population rate: the Hilbert phase of a broadband signal
    is mostly noise. Spikes closer than edge to either end of [t_start,
    t_end) are not used (filter edge effects); they still count in r(t).
    The population signal is built from the spikes, binned at dt (the
    simulation step), so every neuron's own contribution can be removed
    exactly. The PPC is unbiased but not less noisy with few spikes: its
    standard error grows as M_i falls. Values of PPC are squared-PLV-like:
    PPC = 0.1 is a PLV of about 0.3.
"""

import numpy as np
from brian2 import second
from scipy.signal import butter, hilbert, sosfiltfilt

from measures.PLV import network_spikes


# --- PPC from phases -------------------------------------------------------

def ppc_spikes(phases):
    """PPC_i = (|sum_k exp(i theta_k)|^2 - M) / (M (M - 1)) (Vinck et al.
    2010, eq. 14), the mean of cos(theta_j - theta_k) over all M (M - 1) / 2
    pairs of spikes; NaN if there are fewer than 2 spikes.
    """
    phases = np.asarray(phases, dtype=float)
    M = phases.size
    if M < 2:
        return np.nan
    s = np.abs(np.sum(np.exp(1j * phases))) ** 2
    return (s - M) / (M * (M - 1))


def ppc_values(idx, phases, n_neurons):
    """PPC_i of every neuron 0 .. n_neurons-1 from the neuron index idx and
    the phase of every spike (any order); NaN for neurons with < 2 spikes.
    """
    idx = np.asarray(idx, dtype=int)
    phases = np.asarray(phases, dtype=float)
    M = np.bincount(idx, minlength=n_neurons).astype(float)
    C = np.bincount(idx, weights=np.cos(phases), minlength=n_neurons)
    S = np.bincount(idx, weights=np.sin(phases), minlength=n_neurons)
    out = np.full(n_neurons, np.nan)
    ok = M >= 2
    out[ok] = (C[ok] ** 2 + S[ok] ** 2 - M[ok]) / (M[ok] * (M[ok] - 1))
    return out


# --- phases of the spikes against the population signal --------------------

def analytic_signal(x, fs, freq_band, order=4):
    """Analytic signal z = A exp(i phi) of x (last axis = time, sampled at
    fs Hz) after a zero-phase Butterworth band-pass in freq_band (Hz)."""
    nyq = 0.5 * fs
    low, high = freq_band
    if not 0 < low < high < nyq:
        raise ValueError(f"freq_band must satisfy 0 < low < high < {nyq} Hz")
    sos = butter(order, [low / nyq, high / nyq], btype='band', output='sos')
    return hilbert(sosfiltfilt(sos, x))


def analytic_kernel(fs, freq_band, order=4, n_max=None, tol=1e-6):
    """Impulse response h of band-pass (as in analytic_signal) + Hilbert
    transform: complex array of odd length 2K + 1, with h[K] the response
    at lag 0, cut where |h| < tol * max|h|. n_max bounds its length (e.g.
    the length of the signal).
    """
    K = int(round(2.0 * fs))                   # 2 s on each side to start
    if n_max is not None:
        K = min(K, max(1, (n_max - 1) // 2))
    delta = np.zeros(2 * K + 1)
    delta[K] = 1.0
    h = analytic_signal(delta, fs, freq_band, order)
    big = np.flatnonzero(np.abs(h) >= tol * np.abs(h).max())
    half = max(K - big[0], big[-1] - K)
    return h[K - half:K + half + 1]


def _self_contribution(idx, n, h):
    """z_i(n_k) = sum_k' h[n_k - n_k'] over the spikes k' of the same
    neuron, for every spike k; idx, n sorted by neuron, then time step."""
    K = (len(h) - 1) // 2
    z = np.full(len(n), h[K], dtype=complex)
    d = 1
    while d < len(n):
        lag = n[d:] - n[:-d]                    # >= 0 within a neuron
        pair = (idx[d:] == idx[:-d]) & (lag <= K)
        if not pair.any():
            break
        a = np.flatnonzero(pair)                # earlier spike: a, later: a+d
        np.add.at(z, a, h[K - lag[a]])
        np.add.at(z, a + d, h[K + lag[a]])
        d += 1
    return z


def spike_phases_monitor(spike_monitor, n_neurons, dt, t_start, t_end,
                         freq_band, exclude_self=True, edge=0.1, order=4):
    """Neuron index and phase theta of every spike of a SpikeMonitor in
    [t_start + edge, t_end - edge) (seconds), against the population rate
    of its n_neurons neurons, binned at dt and band-passed in freq_band (Hz).

    With exclude_self, the phase of neuron i's spikes is that of the rate
    of the other neurons, r_{-i}(t) (see the module notes); without it, of
    the rate of all of them. Phases are in (-pi, pi], 0 = peak of the
    filtered rate. Returns (idx, theta), sorted by neuron, then time.
    """
    idx, z = _spike_analytic(spike_monitor, dt, t_start, t_end, freq_band,
                             exclude_self, edge, order)
    return idx, np.angle(z)


def _spike_analytic(spike_monitor, dt, t_start, t_end, freq_band,
                    exclude_self, edge, order):
    """(idx, z): analytic signal of the (other neurons') spike counts at
    every spike, as in spike_phases_monitor."""
    idx, n, z, _, keep = _prepare(spike_monitor, dt, t_start, t_end,
                                  freq_band, exclude_self, edge, order)
    return idx[keep], z[keep]


def _prepare(spike_monitor, dt, t_start, t_end, freq_band, exclude_self,
             edge, order):
    """Every spike in [t_start, t_end), sorted by neuron, then time: neuron
    idx, time step n from t_start, analytic signal z of the spike counts at
    the spike (minus the neuron's own contribution if exclude_self), the
    kernel h (None without exclude_self) and the mask keep of the spikes
    farther than edge from both ends."""
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    k0 = int(round(t_start / dt))
    n_steps = int(round(t_end / dt)) - k0
    if t_end - t_start <= 2 * edge:
        raise ValueError("[t_start, t_end) is shorter than 2 * edge")

    idx = np.asarray(spike_monitor.i, dtype=int)
    t = np.asarray(spike_monitor.t / second)
    # time step of every spike from t_start; rounding guards grid spikes
    n = np.floor(np.round(t / dt, 6)).astype(int) - k0
    inside = (n >= 0) & (n < n_steps)
    idx, n = idx[inside], n[inside]
    order_ = np.lexsort((n, idx))
    idx, n = idx[order_], n[order_]

    counts = np.bincount(n, minlength=n_steps).astype(float)
    z = analytic_signal(counts, 1 / dt, freq_band, order)[n]
    h = None
    if exclude_self:
        h = analytic_kernel(1 / dt, freq_band, order, n_max=n_steps)
        z = z - _self_contribution(idx, n, h)

    e = int(round(edge / dt))
    keep = (n >= e) & (n < n_steps - e)
    return idx, n, z, h, keep


def ppc_monitor(spike_monitor, n_neurons, dt, t_start, t_end, freq_band,
                exclude_self=True, edge=0.1, order=4):
    """PPC_i of every neuron recorded by a SpikeMonitor, against the phase
    of the rate of the other neurons of the monitor (see
    spike_phases_monitor). NaN for neurons with fewer than 2 spikes.
    """
    idx, theta = spike_phases_monitor(spike_monitor, n_neurons, dt, t_start,
                                      t_end, freq_band, exclude_self, edge,
                                      order)
    return ppc_values(idx, theta, n_neurons)


# --- spike-spike: pairs of neurons ------------------------------------------

def ppc_pair(phases_i, phases_j):
    """PPC_ij = Re(S_i conj(S_j)) / (M_i M_j), S = sum_k exp(i theta_k): the
    mean of cos(theta_ik - theta_jl) over all M_i M_j pairs of one spike of
    neuron i and one of neuron j; NaN if either has no spikes.
    """
    a = np.asarray(phases_i, dtype=float)
    b = np.asarray(phases_j, dtype=float)
    if a.size == 0 or b.size == 0:
        return np.nan
    return np.real(np.sum(np.exp(1j * a)) * np.conj(np.sum(np.exp(1j * b)))) \
        / (a.size * b.size)


def _cross_contribution(n_target, n_source, h):
    """sum_l h[n_target_k - n_source_l] over the source spikes l, for every
    target spike k: the source neuron's part of z at the target's spikes."""
    K = (len(h) - 1) // 2
    lag = n_target[:, None] - n_source[None, :]
    near = np.abs(lag) <= K
    return np.where(near, h[K + np.clip(lag, -K, K)], 0).sum(axis=1)


def ppc_pairs_monitor(spike_monitor, n_neurons, dt, t_start, t_end,
                      freq_band, pairs, exclude_pair=True, edge=0.1,
                      order=4):
    """Spike-spike PPC_ij (ppc_pair) of every pair (i, j) in pairs (array
    of shape (n_pairs, 2), i != j), from the phases of their spikes in the
    population rate of the n_neurons neurons of a SpikeMonitor (as in
    spike_phases_monitor). With exclude_pair, both phases are those of the
    rate of the other neurons, r_{-i,-j}(t). NaN if i or j has no spike in
    [t_start + edge, t_end - edge).
    """
    pairs = np.atleast_2d(np.asarray(pairs, dtype=int))
    if np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError("the two neurons of a pair must differ")
    idx, n, z, h, keep = _prepare(spike_monitor, dt, t_start, t_end,
                                  freq_band, exclude_pair, edge, order)
    starts = np.searchsorted(idx, np.arange(n_neurons + 1))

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
    return values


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


# --- from the dict returned by run_brunel -----------------------------------

def _window(result, t_end):
    dt = float(result['rateE'].clock.dt / second)
    if t_end is None:
        t_end = len(result['rateE'].rate) * dt
    return dt, t_end


def network_spike_phases(result, freq_band, t_start=0.0, t_end=None,
                         exclude_self=True, edge=0.1, order=4):
    """(idx, theta) of every spike of the network against the whole-network
    rate (minus the neuron itself, by default); neurons indexed as in
    PLV.network_spikes (E cells 0 .. NE-1, then I cells).
    """
    dt, t_end = _window(result, t_end)
    return spike_phases_monitor(network_spikes(result),
                                result['NE'] + result['NI'], dt, t_start,
                                t_end, freq_band, exclude_self, edge, order)


def ppc(result, freq_band, t_start=0.0, t_end=None, exclude_self=True,
        edge=0.1, order=4):
    """PPC_i of every neuron of the network to the phase of the rate of the
    rest of the network, from the dict returned by run_brunel.

    As PLV.plv, E and I cells are one population. t_end defaults to the end
    of the simulation. Returns one value per neuron, indexed as in
    PLV.network_spikes (NaN with fewer than 2 spikes).
    """
    idx, theta = network_spike_phases(result, freq_band, t_start, t_end,
                                      exclude_self, edge, order)
    return ppc_values(idx, theta, result['NE'] + result['NI'])


def ppc_pairs(result, freq_band, pairs=None, n_pairs=1000, seed=None,
              t_start=0.0, t_end=None, exclude_pair=True, edge=0.1, order=4):
    """Spike-spike PPC_ij of pairs of neurons of the network (indexed as in
    PLV.network_spikes), against the rate of the rest of the network, from
    the dict returned by run_brunel. pairs=None draws n_pairs random pairs
    (random_pairs, with seed). Returns (pairs, values).
    """
    N = result['NE'] + result['NI']
    if pairs is None:
        pairs = random_pairs(N, n_pairs, seed)
    dt, t_end = _window(result, t_end)
    values = ppc_pairs_monitor(network_spikes(result), N, dt, t_start, t_end,
                               freq_band, pairs, exclude_pair, edge, order)
    return pairs, values
