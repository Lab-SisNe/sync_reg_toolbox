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
    - PLV of two continuous signals x, y (amplitudes ignored):
          PLV = | <exp(i (phi_x(t) - phi_y(t)))>_t |

Functions
    instantaneous_phase(y, dt, freq_band=None)
        phi(t) in (-pi, pi]; freq_band=None only removes the mean
    phase_at_spikes(ts, phase, dt, t0=0.0)
        phi_pop at the spike times ts
    plv_spikes(phases)
        PLV of one neuron from the phases of its spikes
    plv_population(trains, signal, dt, t_start, t_end, freq_band)
        PLV_i of every neuron of a population against a population signal
        (e.g. the population rate or an LFP proxy)
    plv_pair(phase_a, phase_b)
        PLV of two phase series
    plv_signal_pair(x, y, dt, freq_band=None)
        PLV of two continuous signals
    plv_signals(signals, dt, freq_band=None, n_pairs=500, seed=None)
        PLV of random pairs of rows of an (n, n_samples) array

Example
    from measures.PLV import plv_population, plv_signal_pair
    plv_i = plv_population(trains, rate, dt=1e-4, t_start=0.2, t_end=2.0,
                           freq_band=(80, 140))
    value = plv_signal_pair(x, y, dt=1e-4, freq_band=(30, 50))

Notes
    trains is a list of spike-time arrays, one per neuron. Times in
    seconds, frequencies in Hz; signals are sampled every dt from t = 0.
    Choose freq_band around the rhythm (from the PSD): the phase of a
    broadband signal is mostly noise. PLV is not 0 without locking: M
    random arrows average to about sqrt(pi / 4M), so neurons with few
    spikes have inflated PLV_i (one spike gives 1); PPC.py corrects this. A
    constant phase lag still gives PLV = 1. A neuron's own spikes are part
    of a population signal built from all spikes and pull its phase towards
    themselves; PPC.py leaves them out.
"""

import numpy as np

from helpers.signals import analytic_signal
from helpers.trains import draw_pairs


def instantaneous_phase(y, dt, freq_band=None, order=4):
    """phi(t) in (-pi, pi] of y (last axis = time, sampled every dt), the
    angle of its analytic signal z = A exp(i phi) after a zero-phase
    Butterworth band-pass in freq_band (Hz); freq_band=None only removes
    the mean."""
    return np.angle(analytic_signal(y, dt, freq_band, order))


# --- spike-to-population PLV --------------------------------------------------

def phase_at_spikes(ts, phase, dt, t0=0.0):
    """phi_pop(t_ik): the sample of phase (step dt, first sample at t0) in
    whose bin each spike time of ts falls."""
    # rounded before the floor, so that a spike on a sample time keeps its
    # own sample despite float error
    k = np.floor(np.round((np.asarray(ts) - t0) / dt, 6)).astype(int)
    return phase[k]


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
    t0, t1 = k0 * dt, k1 * dt

    plv = np.full(len(trains), np.nan)
    for i, ts in enumerate(trains):
        ts = np.asarray(ts, dtype=float)
        ts = ts[(ts >= t0) & (ts < t1)]
        if len(ts):
            plv[i] = plv_spikes(phase_at_spikes(ts, phase, dt, t0))
    return plv


# --- continuous signals -----------------------------------------------------

def plv_pair(phase_a, phase_b):
    """PLV = |<exp(i (phi_a - phi_b))>_t| of two phase series."""
    return np.abs(np.mean(np.exp(1j * (phase_a - phase_b))))


def plv_signal_pair(x, y, dt, freq_band=None, order=4):
    """PLV of two continuous signals x and y sampled every dt."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same length")
    return plv_pair(instantaneous_phase(x, dt, freq_band, order),
                    instantaneous_phase(y, dt, freq_band, order))


def plv_signals(signals, dt, freq_band=None, n_pairs=500, seed=None,
                order=4):
    """PLV of n_pairs random pairs of rows of signals, an array of shape
    (n_signals, n_samples) sampled every dt (e.g. LFP or EEG channels)."""
    signals = np.atleast_2d(np.asarray(signals, dtype=float))
    if signals.shape[0] < 2:
        raise ValueError("need at least two signals")
    phases = instantaneous_phase(signals, dt, freq_band, order)
    return np.array([plv_pair(phases[a], phases[b])
                     for a, b in draw_pairs(signals.shape[0], n_pairs, seed)])
