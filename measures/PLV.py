# Returns the phase locking value PLV of each cell's spikes to the phase of
# the population signal, and the PLV between pairs of continuous signals

"""
Phase locking value (PLV) - user guide
======================================

Metric
    How consistent a phase is: each phase becomes a unit arrow exp(i phi)
    and the PLV is the length of their average, from 0 (arrows in all
    directions) to 1 (all aligned). Phases come from the analytic signal
    z(t) = y(t) + i H[y(t)] = A(t) exp(i phi(t)) after band-pass filtering.
    - Spike-derived PLV of neuron i, with phi_pop the phase of a population
      signal at its M_i spike times:
          PLV_i = | 1/M_i sum_k exp(i phi_pop(t_ik)) |
    - Continuous PLV of two signals x, y (amplitudes ignored):
          PLV = | <exp(i (phi_x(t) - phi_y(t)))>_t |

Functions
    instantaneous_phase(y, fs, freq_band=None)
        phi(t) in (-pi, pi]; freq_band=None only removes the mean
    spike_phases(ts, phase, dt, t0=0.0)
        phi_pop at the spike times ts
    plv_spikes(phases)
        PLV of one neuron from its spike phases (NaN if no spikes)
    plv_monitor(spike_monitor, n_neurons, signal, dt, t_start, t_end,
                freq_band)
        PLV_i of every neuron of a SpikeMonitor against any population
        signal sampled every dt from t = 0 (e.g. an LFP proxy)
    population_signal(result), network_spikes(result)
        whole-network rate (y, dt) and spikes, from run_brunel's dict
    plv(result, freq_band, t_start=0.0, t_end=None)
        PLV_i of every neuron of the network against the network rate
    plv_pair(phase_a, phase_b)
        PLV of two phase series
    plv_signal_pair(x, y, fs, freq_band=None)
        continuous PLV of two signals sampled at fs Hz
    plv_signals(signals, fs, freq_band=None, n_pairs=500, seed=None)
        continuous PLV of random pairs of rows of an (n, n_samples) array

Example
    from measures.PLV import plv, plv_signal_pair
    plv_i = plv(result, freq_band=(80, 140), t_start=0.2)
    value = plv_signal_pair(x, y, fs=1e4, freq_band=(30, 50))

Notes
    Times in seconds, frequencies in Hz; note that the continuous functions
    take the sampling rate fs, the spike functions the step dt. Choose
    freq_band around the rhythm (from the PSD): the Hilbert phase of a
    broadband signal is mostly noise. PLV is not 0 without locking: M
    random arrows average to ~sqrt(pi / 4M), so neurons with few spikes
    have inflated PLV_i (a single spike gives 1). A constant phase lag
    still gives PLV = 1.
"""

from types import SimpleNamespace

import numpy as np
from brian2 import Hz, second
from scipy.signal import butter, sosfiltfilt, hilbert


def instantaneous_phase(y, fs, freq_band=None, order=4):
    """phi(t) in (-pi, pi] from the analytic signal (eq. z(t)):

        z(t) = y(t) + i H[y(t)] = A(t) exp[i phi(t)],

    with the phase taken by the four-quadrant arctangent (np.angle).
    y (last axis = time, sampled at fs Hz) is first passed through a
    zero-phase Butterworth band-pass filter in freq_band (Hz). With
    freq_band=None it is not filtered, only its mean is removed: a
    constant offset (e.g. the mean firing rate) would otherwise pin the
    phase near 0.
    """
    y = np.asarray(y, dtype=float)
    if freq_band is None:
        y = y - y.mean(axis=-1, keepdims=True)
    else:
        nyq = 0.5 * fs
        low, high = freq_band
        if not 0 < low < high < nyq:
            raise ValueError(f"freq_band must satisfy 0 < low < high < {nyq} Hz")
        sos = butter(order, [low / nyq, high / nyq], btype='band',
                     output='sos')
        y = sosfiltfilt(sos, y)
    return np.angle(hilbert(y))


# --- spike-derived PLV ----------------------------------------------------

def spike_phases(ts, phase, dt, t0=0.0):
    """phi_pop(t_ik): the phase sample (step dt, first sample at t0) of the
    bin that contains each spike time in ts.
    """
    # rounding guards spikes on the dt grid against float error
    k = np.floor(np.round((np.asarray(ts) - t0) / dt, 6)).astype(int)
    return phase[k]


def plv_spikes(phases):
    """PLV_i = |1/M sum_k exp[i phi_pop(t_ik)]| over the M spike phases of
    one neuron; NaN if it has no spikes.
    """
    if len(phases) == 0:
        return np.nan
    return np.abs(np.mean(np.exp(1j * np.asarray(phases))))


def plv_monitor(spike_monitor, n_neurons, signal, dt, t_start, t_end,
                freq_band, order=4):
    """PLV_i of every neuron recorded by a SpikeMonitor, relative to the
    phase of the population signal y(t).

    signal is y(t) sampled every dt seconds from t = 0 (as a Brian
    monitor records it). Its phase is computed on [t_start, t_end)
    (seconds) after band-passing in freq_band (Hz; None = mean removed
    only, see instantaneous_phase), and every spike in that interval
    contributes its phase phi_pop(t_ik). Neurons without spikes get NaN.
    """
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    k0 = int(round(t_start / dt))
    k1 = min(int(round(t_end / dt)), len(signal))
    phase = instantaneous_phase(np.asarray(signal)[k0:k1], 1 / dt, freq_band,
                                order)
    t0, t1 = k0 * dt, k1 * dt

    idx = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    keep = (t >= t0) & (t < t1)
    idx, t = idx[keep], t[keep]
    phi = spike_phases(t, phase, dt, t0)

    plv = np.full(n_neurons, np.nan)
    order_ = np.argsort(idx, kind='stable')
    idx, phi = idx[order_], phi[order_]
    bounds = np.flatnonzero(np.diff(idx)) + 1
    for ids, ph in zip(np.split(idx, bounds), np.split(phi, bounds)):
        if len(ids):
            plv[ids[0]] = plv_spikes(ph)
    return plv


def population_signal(result):
    """y(t): firing rate (Hz) of the whole network, (NE r_E + NI r_I) / N,
    and its sampling step dt (s), from the dict returned by run_brunel.
    """
    NE, NI = result['NE'], result['NI']
    r_E = np.asarray(result['rateE'].rate / Hz)
    r_I = np.asarray(result['rateI'].rate / Hz)
    dt = float(result['rateE'].clock.dt / second)
    return (NE * r_E + NI * r_I) / (NE + NI), dt


def network_spikes(result):
    """Spikes of the whole network as one SpikeMonitor-like object (.i, .t),
    from the dict returned by run_brunel. Neurons are indexed as in the
    network: E cells 0 .. NE-1, then I cells NE .. N-1.
    """
    i = np.concatenate([np.asarray(result['spE'].i),
                        np.asarray(result['spI'].i) + result['NE']])
    t = np.concatenate([np.asarray(result['spE'].t / second),
                        np.asarray(result['spI'].t / second)])
    return SimpleNamespace(i=i, t=t * second)


def plv(result, freq_band, t_start=0.0, t_end=None, order=4):
    """PLV_i of every neuron of the network to the phase of the
    whole-network rate, from the dict returned by run_brunel.

    E and I cells are not separated: in the Brunel model they have the same
    dynamics and inputs. freq_band (Hz) should bracket the population
    rhythm; None skips the filter. t_end defaults to the end of the
    simulation. Returns an array with one value per neuron, indexed as in
    network_spikes (NaN if silent).
    """
    y, dt = population_signal(result)
    if t_end is None:
        t_end = len(y) * dt
    return plv_monitor(network_spikes(result), result['NE'] + result['NI'],
                       y, dt, t_start, t_end, freq_band, order)


# --- continuous signals ---------------------------------------------------

def plv_pair(phase_a, phase_b):
    """PLV = |<exp(i (phi_a - phi_b))>_t| between two phase time series."""
    return np.abs(np.mean(np.exp(1j * (phase_a - phase_b))))


def plv_signal_pair(x, y, fs, freq_band=None, order=4):
    """PLV between two continuous signals x and y sampled at fs (Hz)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same length")
    return plv_pair(instantaneous_phase(x, fs, freq_band, order),
                    instantaneous_phase(y, fs, freq_band, order))


def plv_signals(signals, fs, freq_band=None, n_pairs=500, seed=None,
                order=4):
    """PLV of n_pairs random pairs of rows of signals, an array of shape
    (n_signals, n_samples) sampled at fs (Hz), e.g. LFP or EEG channels.

    Returns an array with one PLV per pair.
    """
    signals = np.atleast_2d(np.asarray(signals, dtype=float))
    if signals.shape[0] < 2:
        raise ValueError("need at least two signals")
    phases = instantaneous_phase(signals, fs, freq_band, order)

    rng = np.random.default_rng(seed)
    values = np.empty(n_pairs)
    for k in range(n_pairs):
        a, b = rng.choice(signals.shape[0], size=2, replace=False)
        values[k] = plv_pair(phases[a], phases[b])
    return values
