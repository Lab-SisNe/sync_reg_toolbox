# Returns the phase locking value PLV of each cell's spikes to the phase of
# the population signal, and the PLV between pairs of continuous signals

"""
Phase locking value (PLV) - user tutorial
=========================================

The PLV measures how consistent a phase is: every phase value becomes a unit
arrow exp(i phi), and the PLV is the length of the average arrow, from 0
(arrows in all directions) to 1 (all arrows aligned). This module computes
it in two ways:

1. Spike-derived PLV (spike-field locking), one value per neuron:
       PLV_i = | 1/M sum_k exp[i phi_pop(t_ik)] |
   where phi_pop(t_ik) is the phase of the population signal y(t) at each
   of the M spikes of neuron i. Do neurons fire at a preferred phase of the
   population rhythm?

2. Continuous PLV between two signals x(t) and y(t):
       PLV = | <exp[i (phi_x(t) - phi_y(t))]>_t |
   Is their phase difference stable over time? Amplitudes are ignored.

Phases always come from the analytic signal z(t) = y(t) + i H[y(t)]
(Hilbert transform), after a zero-phase Butterworth band-pass filter.

Units: times in seconds, frequencies in Hz. Run from the repository root so
that `measures` and `network` can be imported.


Functions
---------
Spike-derived PLV
    plv(result, freq_band, t_start, t_end)       -> PLV_i per neuron
    plv_monitor(spike_monitor, n_neurons, signal, dt, t_start, t_end,
                freq_band)                       -> PLV_i per neuron
    population_signal(result)                    -> (y, dt) whole-network rate
    network_spikes(result)                       -> whole-network spikes
    spike_phases(ts, phase, dt, t0)              -> phi_pop at spike times
    plv_spikes(phases)                           -> PLV of one neuron
Continuous PLV
    plv_signal_pair(x, y, fs, freq_band)         -> one pair of signals
    plv_signals(signals, fs, freq_band, n_pairs) -> random pairs of channels
    plv_pair(phase_a, phase_b)                   -> PLV of two phase series
Shared
    instantaneous_phase(y, fs, freq_band)        -> phi(t) in (-pi, pi]


1. Spike-derived PLV of the Brunel network
------------------------------------------
    import numpy as np
    from network.run_brunel import run_brunel
    from measures.PLV import plv

    result = run_brunel()
    plv_i = plv(result, freq_band=(80, 140), t_start=0.2)

    print(np.nanmean(plv_i), np.nanmedian(plv_i))

plv_i[i] is PLV_i of neuron i (NaN if it did not spike in [t_start,
t_end)), for all N neurons of the network. E and I cells are not
separated, since in the Brunel model they have the same dynamics and
inputs; they keep the network's indexing (E cells first, see
network_spikes). The population signal is the firing rate of the whole
network (see population_signal). t_start=0.2 discards the initial
transient; t_end defaults to the end of the simulation.


2. Choosing freq_band
---------------------
freq_band must bracket the population rhythm, and it is required for the
spike PLV. Find the rhythm in the power spectrum of the population signal:

    from measures.PLV import population_signal
    from measures.PSD import psd

    y, dt = population_signal(result)
    y = y[int(0.2 / dt):]                      # drop the transient
    f, S = psd(y, dt, segment_length=0.4)      # Welch, 2.5 Hz resolution
    print(f[np.argmax(S)])                     # ~100 Hz for the defaults

and take a band around the peak, e.g. (80, 140). With freq_band=None the
signal is not filtered, only its mean is removed; the phase of a broadband
signal is then dominated by noise, so prefer an explicit band. The band
must lie below the Nyquist frequency, 1 / (2 dt).


3. Spike-derived PLV with your own population signal
----------------------------------------------------
plv_monitor works with any spike monitor (an object with .i, the neuron
indices, and .t, the spike times with Brian units) and any population
signal sampled every dt seconds from t = 0, e.g. an LFP proxy. plv() is
this call with the whole-network spikes and rate:

    from measures.PLV import plv_monitor, network_spikes

    y, dt = population_signal(result)          # replace y with your signal
    n_neurons = result['NE'] + result['NI']
    plv_i = plv_monitor(network_spikes(result), n_neurons, y, dt,
                        t_start=0.2, t_end=2.0, freq_band=(80, 140))


4. One neuron, step by step (and its preferred phase)
-----------------------------------------------------
    from brian2 import second
    from measures.PLV import instantaneous_phase, spike_phases, plv_spikes

    y, dt = population_signal(result)
    phase = instantaneous_phase(y, 1 / dt, (80, 140))        # phi_pop(t)
    sp = network_spikes(result)
    ts = np.asarray(sp.t / second)[np.asarray(sp.i) == 0]  # neuron 0
    phi = spike_phases(ts, phase, dt)                      # phi_pop(t_ik)
    print(plv_spikes(phi))                                 # PLV_0
    print(np.angle(np.mean(np.exp(1j * phi))))   # preferred phase (rad)

A preferred phase of 0 means spikes at the peaks of the filtered
population signal, +-pi at its troughs. Note that plv() filters only the
analysed window [t_start, t_end), so its values differ slightly from this
whole-recording version.


5. Continuous PLV
-----------------
    from measures.PLV import plv_signal_pair, plv_signals

    # two signals sampled at fs Hz
    fs = 1000.0
    t = np.arange(0, 5, 1 / fs)
    x = np.sin(2 * np.pi * 40 * t)
    y = np.sin(2 * np.pi * 40 * t + 1.0)          # constant lag
    print(plv_signal_pair(x, y, fs, freq_band=(30, 50)))   # ~1

    # random pairs of rows of an (n_channels, n_samples) array
    channels = np.random.default_rng(0).standard_normal((10, t.size))
    values = plv_signals(channels, fs, freq_band=(30, 50), n_pairs=100,
                         seed=1)
    print(values.mean())                  # small: independent noise

A constant lag still gives PLV ~ 1: the PLV measures consistency of the
phase difference, not zero lag. The continuous functions default to
freq_band=None (no filter, mean removed); pass a band for meaningful
phases.


6. Interpreting the values
--------------------------
- Chance level is not 0. M random arrows average to a length of about
  sqrt(pi / (4 M)): ~0.11 for a neuron with 68 spikes, ~0.40 for 5 spikes.
  Compare PLV_i with this level, or require a minimum number of spikes.
- A neuron with a single spike has PLV_i = 1 by definition.
- For continuous signals the chance level shrinks as
  1 / sqrt(duration * bandwidth).
- The filter needs a few cycles to settle at the edges of the analysed
  window; keep the window much longer than one cycle of the rhythm.
- Run tests/test_plv.py for examples with known answers and a figure of
  each signal next to its PLV distribution.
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
