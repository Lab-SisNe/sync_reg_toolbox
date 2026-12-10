"""
Phase locking value (PLV) - user guide
======================================

Metric
    How consistent a phase is: each phase becomes a unit arrow exp(i phi),
    and the PLV is the length of their average, from 0 (arrows in all
    directions) to 1 (all aligned). Phases come from the analytic signal
    z(t) = y(t) + i H[y(t)] = A(t) exp(i phi(t)) after band-pass filtering.
    - Spike-to-population PLV of neuron i, with phi_pop the phase of a
      population signal at its M_i spike times:
          PLV_i = | 1/M_i sum_k exp(i phi_pop(t_ik)) |
      Against the population rate, phi_pop is the phase of r_{-i}(t), the
      rate of the other neurons, so that neuron i is not part of its own
      reference (plv_rate_population).
    - PLV of two continuous signals x, y (Lachaux et al. 1999), averaged
      over time instead of trials (mean phase coherence, Mormann et al.
      2000), amplitudes ignored:
          PLV = | <exp(i (phi_x(t) - phi_y(t)))>_t |

Computation
    spike_phases_population gives the phase of r_{-i} at the spikes of
    every neuron i from the filtered rate of the whole population. Band-pass
    and Hilbert transform are linear, so the analytic signal of r_{-i} is
    z - z_i, with z that of the whole rate and z_i(t) = sum_k h(t - t_ik)
    the contribution of neuron i, h the response of the filters to one
    spike (analytic_kernel); z_i is only needed at i's own spikes. The PPC
    (PPC.py) takes the same phases.

Functions
    instantaneous_phase(y, dt, freq_band=None)
        phi(t) in (-pi, pi]; freq_band=None only removes the mean
    phase_at_spikes(ts, phase, dt, t0=0.0)
        phi_pop at the spike times ts
    plv_spikes(phases)
        PLV of one neuron from the phases of its spikes
    plv_population(trains, signal, dt, t_start, t_end, freq_band)
        PLV_i of every neuron of a population against a given population
        signal (e.g. an LFP proxy)
    spike_phases_population(trains, dt, t_start, t_end, freq_band,
                            exclude_self=True, edge=0.1)
        (idx, theta): neuron and phase of every spike, against the rate of
        the population (of the other neurons, by default)
    plv_values(idx, phases, n_neurons)
        PLV_i of every neuron from the neuron index and phase of every spike
    plv_rate_population(trains, dt, t_start, t_end, freq_band,
                        exclude_self=True, edge=0.1)
        PLV_i of every neuron against the rate of the other neurons
    plv_pair(phase_a, phase_b)
        PLV of two phase series
    plv_signal_pair(x, y, dt, freq_band=None, edge=0.1)
        PLV of two continuous signals, edge seconds left out at each end
    plv_signals(signals, dt, freq_band=None, n_pairs=500, seed=None,
                edge=0.1)
        PLV of random pairs of rows of an (n, n_samples) array, edge
        seconds left out at each end

Example
    from sync_reg_toolbox.measures.PLV import (
        plv_rate_population, plv_signal_pair)
    plv_i = plv_rate_population(trains, dt=1e-4, t_start=0.2, t_end=2.0,
                                freq_band=(80, 140))
    value = plv_signal_pair(x, y, dt=1e-4, freq_band=(30, 50))

Notes
    trains is a list of spike-time arrays, one per neuron. Times in
    seconds, frequencies in Hz; signals are sampled every dt from t = 0.
    Choose freq_band around the rhythm (from the PSD): the phase of a
    broadband signal is mostly noise. PLV is not 0 without locking: M
    random arrows average to about sqrt(pi / 4M), so neurons with few
    spikes have inflated PLV_i (one spike gives 1); PPC.py corrects this. A
    constant phase lag still gives PLV = 1.

    A neuron's own spikes are part of a population signal built from all
    spikes and pull its phase towards themselves, which raises its PLV even
    with no rhythm. plv_rate_population leaves them out, taking the phase
    of r_{-i} (the rate binned at dt: take dt as the simulation step), and
    drops the spikes closer than edge to either end of [t_start, t_end),
    where the filtered rate is distorted; they still count in the rate.
    plv_population takes the signal as given and uses every spike in the
    window.
"""

import numpy as np

from sync_reg_toolbox.helpers.signals import analytic_signal
from sync_reg_toolbox.helpers.time_grid import bins
from sync_reg_toolbox.helpers.trains import draw_pairs, flatten


def instantaneous_phase(y, dt, freq_band=None, order=4):
    """phi(t) in (-pi, pi] of y (last axis = time, sampled every dt), the
    angle of its analytic signal z = A exp(i phi) after a zero-phase
    Butterworth band-pass in freq_band (Hz); freq_band=None only removes
    the mean."""
    return np.angle(analytic_signal(y, dt, freq_band, order))


# --- spike-to-population PLV --------------------------------------------------

def phase_at_spikes(ts, phase, dt, t0=0.0):
    """phi_pop(t_ik): the sample of phase (step dt, first sample at t0) in
    whose bin [t0 + k dt, t0 + (k + 1) dt) each spike time of ts falls; a
    spike on a sample time keeps its own sample (see helpers/time_grid)."""
    return phase[bins(ts, t0, dt)]


def plv_spikes(phases):
    """PLV_i = |1/M sum_k exp(i phi_k)| of the M spike phases of one
    neuron; NaN without spikes."""
    if len(phases) == 0:
        return np.nan
    return np.abs(np.mean(np.exp(1j * np.asarray(phases))))


def plv_population(trains, signal, dt, t_start, t_end, freq_band, order=4):
    """PLV_i of every neuron against the phase of signal (sampled every dt
    from t = 0), computed on [t_start, t_end) after band-passing in
    freq_band (Hz; None: mean removed only). Every spike in [t_start, t_end)
    contributes its phase. NaN for neurons without spikes there."""
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    k0 = int(round(t_start / dt))
    k1 = min(int(round(t_end / dt)), len(signal))
    phase = instantaneous_phase(np.asarray(signal)[k0:k1], dt, freq_band,
                                order)

    plv = np.full(len(trains), np.nan)
    for i, ts in enumerate(trains):
        k = bins(ts, k0 * dt, dt)            # sample of each spike
        k = k[(k >= 0) & (k < len(phase))]
        if len(k):
            plv[i] = plv_spikes(phase[k])
    return plv


# --- spike phases against the rate of the other neurons ---------------------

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


def plv_values(idx, phases, n_neurons):
    """PLV_i = |sum_k exp(i phi_k)| / M_i of every neuron 0 .. n_neurons-1
    from the neuron index idx and the phase of every spike (in any order);
    NaN without spikes."""
    idx = np.asarray(idx, dtype=int)
    phases = np.asarray(phases, dtype=float)
    M = np.bincount(idx, minlength=n_neurons).astype(float)
    C = np.bincount(idx, weights=np.cos(phases), minlength=n_neurons)
    S = np.bincount(idx, weights=np.sin(phases), minlength=n_neurons)
    out = np.full(n_neurons, np.nan)
    ok = M > 0
    out[ok] = np.hypot(C[ok], S[ok]) / M[ok]
    return out


def plv_rate_population(trains, dt, t_start, t_end, freq_band,
                        exclude_self=True, edge=0.1, order=4):
    """PLV_i of every neuron against the phase of r_{-i}(t), the rate of
    the other neurons binned at dt and band-passed in freq_band (Hz), from
    its spikes in [t_start + edge, t_end - edge) (see
    spike_phases_population); exclude_self=False takes the rate of all
    neurons. NaN for neurons without spikes there."""
    idx, theta = spike_phases_population(trains, dt, t_start, t_end,
                                         freq_band, exclude_self, edge, order)
    return plv_values(idx, theta, len(trains))


# --- continuous signals -----------------------------------------------------

def plv_pair(phase_a, phase_b):
    """PLV = |<exp(i (phi_a - phi_b))>_t| of two phase series."""
    return np.abs(np.mean(np.exp(1j * (phase_a - phase_b))))


def plv_signal_pair(x, y, dt, freq_band=None, edge=0.1, order=4):
    """PLV of two continuous signals x and y sampled every dt, over their
    samples farther than edge (s) from both ends, where the filtered
    signals are distorted."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same length")
    e = int(round(edge / dt))
    if len(x) <= 2 * e:
        raise ValueError("the signals are shorter than 2 * edge")
    inner = slice(e, len(x) - e)
    return plv_pair(instantaneous_phase(x, dt, freq_band, order)[inner],
                    instantaneous_phase(y, dt, freq_band, order)[inner])


def plv_signals(signals, dt, freq_band=None, n_pairs=500, seed=None,
                edge=0.1, order=4):
    """PLV of n_pairs random pairs of rows of signals, an array of shape
    (n_signals, n_samples) sampled every dt (e.g. LFP or EEG channels),
    over the samples farther than edge (s) from both ends, as in
    plv_signal_pair."""
    signals = np.atleast_2d(np.asarray(signals, dtype=float))
    if signals.shape[0] < 2:
        raise ValueError("need at least two signals")
    e = int(round(edge / dt))
    if signals.shape[1] <= 2 * e:
        raise ValueError("the signals are shorter than 2 * edge")
    phases = instantaneous_phase(signals, dt, freq_band, order)[:, e:-e or None]
    return np.array([plv_pair(phases[a], phases[b])
                     for a, b in draw_pairs(signals.shape[0], n_pairs, seed)])
