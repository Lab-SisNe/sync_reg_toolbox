"""
Every measure of measures/ next to its reference implementation.

For each measure there is one function, compute(case) -> (ours, reference),
that applies our code and the reference to exactly the same input (the
same spike trains, pairs or signal) and returns two arrays of the same
shape. The reference is the toolkit function of Table 1.4 of the chapter
(Elephant, PySpike); for the measures marked "own code" there, it is
another established implementation (statsmodels, antropy, specparam,
Brian 2) or the definition written out directly.

Where the reference uses a different convention, the reference is called
with the option that matches our definition (e.g. ddof=1), or its output is
converted exactly (e.g. a constant factor), and the docstring says so. Our
functions are never changed or wrapped to make them agree: a difference
that remains is reported (see README.md).

At the end, CHECKS lists all of them with the number shown in the matrix
(the summary) and what each measure should tell apart.
"""

import logging
import os
import sys
import warnings
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable

import neo
import numpy as np
import quantities as pq
from brian2 import Hz, mV, ms, second
from scipy.signal import welch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cases import DT, N, NU, T

# --- our implementations (the code under test) ---------------------------
from measures.autocovariance import autocovariance, oscillation_period
from measures.coherence import coherence as our_coherence
from measures.CV2 import cv2_monitor
from measures.cross_correlation import cross_correlogram_pair
from measures.FR import neuron_rates_monitor
from measures.ISI_CV import isi_cv_monitor
from measures.ISI_hist import isi_histogram_monitor
from measures.LFP import lfp_proxy, lfp_rate_proxy, phenomenological_lfp
from measures.LV import lv_monitor
from measures.pearson import binned_counts, pearson_pair
from measures.PLV import plv_monitor, plv_signal_pair
from measures.pop_rate import binned_rate_monitor
from measures.pop_rate_kernel import kernel_rate_monitor
from measures.PSD import multitaper_psd, peak_frequency, psd
from measures.spectral_entropy import spectral_entropy
from measures.spike_distances import isi_distance_pair, spike_distance_pair
from measures.STTC import sttc_pair
from measures.synchrony_index import (synchrony_index_monitor,
                                      synchrony_index_voltage_monitor)
from measures.van_rossum import van_rossum_pair
from measures.victor_purpura import victor_purpura_pair

# --- reference implementations --------------------------------------------
import antropy
import brian2 as b2
import pyspike
from elephant import conversion as conv
from elephant import kernels
from elephant import phase_analysis as ph
from elephant import signal_processing as sig
from elephant import spectral as spec
from elephant import spike_train_correlation as corr
from elephant import spike_train_dissimilarity as dis
from elephant import statistics as st
from specparam import SpectralModel
from statsmodels.tsa.stattools import acovf

logging.getLogger('elephant').setLevel(logging.ERROR)
warnings.filterwarnings('ignore')

# --- parameters of the measures ---------------------------------------------
N_SINGLE = 100          # neurons used for the single-neuron measures
N_PAIRS = 50            # pairs (0, 1), (2, 3), ... for the pairwise measures
ISI_BIN, ISI_MAX = 1e-3, 1.0     # s, ISI histogram
CCG_MAX_LAG = 20e-3     # s, cross-correlogram (bins of DT, see below)
CCG_WINDOW = 1e-3       # s, width of the zero-lag window read from it
BIN_PEARSON = 5e-3      # s
DELTA_STTC = 5e-3       # s
Q_VP = 100.0            # 1/s, Victor-Purpura cost (shifts > 2/q = 20 ms never pay)
TAU_VR = 10e-3          # s, van Rossum time constant
H = 2e-3                # s, Gaussian kernel of the kernel rate, chi and the rate LFP proxy
TAU_SIGNAL = 10e-3      # s, exponential filter of the "membrane potentials" (chi from signals)
DT_SIGNAL = 1e-3        # s, their sampling step
T_SKIP = 0.2            # s, onset of the filtered signals left out of the variances
BIN_RATE = 1e-3         # s, bin of the population rate used as continuous signal
SEGMENT = 1.0           # s, Welch segment (1 Hz resolution)
MT_W = 1.0              # Hz, multitaper half-bandwidth
MAX_LAG = 0.1           # s, autocovariance
MIN_HEIGHT = 0.1        # smallest autocorrelation peak taken as a rhythm
F_RANGE = (5.0, 495.0)  # Hz, range searched for f_peak
PLV_BAND = (120.0, 160.0)       # Hz, band-pass before the Hilbert transform
TAU_E, TAU_I, W_E, W_I = 5e-3, 10e-3, 1.0, 0.5   # phenomenological LFP proxy
NE = 4 * N // 5         # the first 80% of the neurons are "excitatory" (LFP proxies)
LFP_N, LFP_T = 100, 5.0         # neurons and duration (s) of the synaptic-current proxy
LFP_P, LFP_J, LFP_G, LFP_D = 0.1, 0.1, 5.0, 2e-3  # connection prob., J (mV), g, delay (s)


# --- adapters: the same spike trains in the format each code expects -------

def as_monitor(trains, dt=DT):
    """Object like a Brian 2 SpikeMonitor (.i, .t, .clock.dt), what our
    *_monitor functions take."""
    i = np.concatenate([np.full(len(t), k) for k, t in enumerate(trains)])
    return SimpleNamespace(i=i.astype(int), t=np.concatenate(trains) * second,
                           clock=SimpleNamespace(dt=dt * second))


def as_neo(train, shift=0.0):
    """neo.SpikeTrain on [0, T], what Elephant takes."""
    return neo.SpikeTrain((train + shift) * pq.s, t_start=0 * pq.s,
                          t_stop=T * pq.s)


def as_pyspike(train):
    return pyspike.SpikeTrain(train, [0.0, T])


def pairs(case):
    """The pairs (0, 1), (2, 3), ...: in the antiphase case each pair is
    one neuron of each phase."""
    return [(case.trains[2 * k], case.trains[2 * k + 1])
            for k in range(N_PAIRS)]


def population_rate(trains, bin_size=BIN_RATE):
    """Spikes per bin / (number of neurons * bin), in Hz. Counted on
    integer time steps, so a spike on a bin edge is never misplaced; this
    is the input signal, shared by ours and the reference."""
    steps_per_bin = int(round(bin_size / DT))
    n_bins = int(round(T / bin_size))
    steps = np.round(np.concatenate(trains) / DT).astype(int)
    counts = np.bincount(steps // steps_per_bin, minlength=n_bins)[:n_bins]
    return counts / (len(trains) * bin_size)


def signals(case):
    """Continuous signals of a case: the rate of the whole population and of
    each half (neurons 0 .. N/2-1 and N/2 .. N-1), in bins of BIN_RATE."""
    half = N // 2
    return (population_rate(case.trains), population_rate(case.trains[:half]),
            population_rate(case.trains[half:]))


def rate_monitor(trains, dt=DT):
    """Object like a Brian 2 PopulationRateMonitor (.t, .rate, .clock.dt)."""
    n_steps = int(round(T / dt))
    steps = np.round(np.concatenate(trains) / dt).astype(int)
    rate = np.bincount(steps, minlength=n_steps) / (len(trains) * dt)
    return SimpleNamespace(t=np.arange(n_steps) * dt * second, rate=rate * Hz,
                           clock=SimpleNamespace(dt=dt * second))


def network_result(case):
    """Dict like the one returned by run_brunel: the first NE neurons as the
    E population, the others as the I population."""
    E, I = case.trains[:NE], case.trains[NE:]
    return dict(spE=as_monitor(E), spI=as_monitor(I), NE=len(E), NI=len(I),
                rateE=rate_monitor(E), rateI=rate_monitor(I))


def elephant_rate(trains, kernel, cutoff, sampling=DT, center=True):
    """Elephant's kernel-smoothed rate, averaged over the trains (Hz)."""
    rate = st.instantaneous_rate([as_neo(t) for t in trains],
                                 sampling_period=sampling * pq.s,
                                 kernel=kernel, cutoff=cutoff,
                                 t_start=0 * pq.s, t_stop=T * pq.s,
                                 center_kernel=center, pool_spike_trains=True)
    return rate.rescale('Hz').magnitude.ravel()


# =============================================================================
# Single-neuron measures (the first N_SINGLE neurons)
# =============================================================================

def firing_rate(case):
    """nu_i = n_i / T. Reference: Elephant st.mean_firing_rate."""
    trains = case.trains[:N_SINGLE]
    ours = neuron_rates_monitor(as_monitor(trains), N_SINGLE, 0.0, T)
    ref = [st.mean_firing_rate(as_neo(t)).rescale('Hz').magnitude.item()
           for t in trains]
    return ours, np.array(ref)


def isi_histogram(case):
    """Pooled ISI histogram (1 ms bins). Reference: Elephant st.isi, then
    np.histogram on the same bin edges."""
    trains = case.trains[:N_SINGLE]
    edges, ours = isi_histogram_monitor(as_monitor(trains), ISI_BIN,
                                        max_isi=ISI_MAX)
    isis = np.concatenate([st.isi(as_neo(t)).rescale('s').magnitude
                           for t in trains])
    ref, _ = np.histogram(isis, bins=edges)
    return ours, ref


def cv_isi(case):
    """CV of the ISIs. Reference: Elephant st.cv(st.isi(train), ddof=1).
    Elephant's default (ddof=0) divides the variance by n, ours by n - 1."""
    trains = case.trains[:N_SINGLE]
    ours = isi_cv_monitor(as_monitor(trains), N_SINGLE)
    ref = [st.cv(st.isi(as_neo(t)).magnitude, ddof=1) for t in trains]
    return ours, np.array(ref)


def cv2(case):
    """CV2. Reference: Elephant st.cv2(st.isi(train))."""
    trains = case.trains[:N_SINGLE]
    ours = cv2_monitor(as_monitor(trains), N_SINGLE)
    ref = [st.cv2(st.isi(as_neo(t)).magnitude) for t in trains]
    return ours, np.array(ref)


def lv(case):
    """L_V. Reference: Elephant st.lv(st.isi(train))."""
    trains = case.trains[:N_SINGLE]
    ours = lv_monitor(as_monitor(trains), N_SINGLE)
    ref = [st.lv(st.isi(as_neo(t)).magnitude) for t in trains]
    return ours, np.array(ref)


# =============================================================================
# Pairwise measures (the pairs (0, 1), (2, 3), ...)
# =============================================================================

def cross_correlogram(case):
    """Cross-correlogram, normalized by nu_a nu_b (1 - |tau|/T) (1 = chance).
    Reference: Elephant corr.cross_correlation_histogram.

    Elephant bins each train and then correlates the counts; we bin the
    spike-time differences. The two agree exactly when the bin is the time
    step DT, so both are computed with bins of DT; the matrix then reads
    the 10 lags in [-0.5, 0.5) ms, i.e. a 1 ms bin centred on zero."""
    K = int(round(CCG_MAX_LAG / DT))
    lags = np.arange(-K, K + 1) * DT
    ours, ref = [], []
    for a, b in pairs(case):
        ours.append(cross_correlogram_pair(a, b, DT, CCG_MAX_LAG, 0.0, T,
                                           normalize=True)[1])
        binned = [conv.BinnedSpikeTrain(as_neo(x), bin_size=DT * pq.s,
                                        t_start=0 * pq.s, t_stop=T * pq.s)
                  for x in (a, b)]
        counts, _ = corr.cross_correlation_histogram(*binned, window=[-K, K])
        chance = (len(a) / T) * (len(b) / T) * (1 - np.abs(lags) / T)
        ref.append(counts.magnitude.ravel() / (T * DT) / chance)
    return np.array(ours), np.array(ref)


def pearson(case):
    """Binned Pearson correlation (5 ms bins). Reference: Elephant
    corr.correlation_coefficient on a conv.BinnedSpikeTrain."""
    n_bins = int(round(T / BIN_PEARSON))
    ours, ref = [], []
    for a, b in pairs(case):
        ours.append(pearson_pair(binned_counts(a, BIN_PEARSON, 0.0, n_bins),
                                 binned_counts(b, BIN_PEARSON, 0.0, n_bins)))
        binned = conv.BinnedSpikeTrain([as_neo(a), as_neo(b)],
                                       bin_size=BIN_PEARSON * pq.s,
                                       t_start=0 * pq.s, t_stop=T * pq.s)
        ref.append(corr.correlation_coefficient(binned)[0, 1])
    return np.array(ours), np.array(ref)


def sttc(case):
    """STTC (Delta = 5 ms). Reference: Elephant
    corr.spike_time_tiling_coefficient."""
    ours = [sttc_pair(a, b, DELTA_STTC, 0.0, T) for a, b in pairs(case)]
    ref = [corr.spike_time_tiling_coefficient(as_neo(a), as_neo(b),
                                              dt=DELTA_STTC * pq.s)
           for a, b in pairs(case)]
    return np.array(ours), np.array(ref)


def victor_purpura(case):
    """Victor-Purpura distance (q = 100/s). Reference: Elephant
    dis.victor_purpura_distance."""
    ours = [victor_purpura_pair(a, b, Q_VP) for a, b in pairs(case)]
    ref = [dis.victor_purpura_distance([as_neo(a), as_neo(b)],
                                       cost_factor=Q_VP * pq.Hz)[0, 1]
           for a, b in pairs(case)]
    return np.array(ours), np.array(ref)


def van_rossum(case):
    """van Rossum distance (tau = 10 ms). Reference: Elephant
    dis.van_rossum_distance, which integrates to infinity (our t_end=np.inf)
    and normalizes by 2/tau instead of 1/tau (van Rossum 2001): its values
    are divided by sqrt(2), an exact conversion."""
    ours = [van_rossum_pair(a, b, TAU_VR, np.inf) for a, b in pairs(case)]
    ref = [dis.van_rossum_distance([as_neo(a), as_neo(b)],
                                   time_constant=TAU_VR * pq.s)[0, 1]
           / np.sqrt(2) for a, b in pairs(case)]
    return np.array(ours), np.array(ref)


def isi_distance(case):
    """ISI-distance on [0, T]. Reference: PySpike isi_distance."""
    ours = [isi_distance_pair(a, b, 0.0, T) for a, b in pairs(case)]
    ref = [pyspike.isi_distance(as_pyspike(a), as_pyspike(b))
           for a, b in pairs(case)]
    return np.array(ours), np.array(ref)


def spike_distance(case):
    """SPIKE-distance on [0, T]. Reference: PySpike spike_distance."""
    ours = [spike_distance_pair(a, b, 0.0, T) for a, b in pairs(case)]
    ref = [pyspike.spike_distance(as_pyspike(a), as_pyspike(b))
           for a, b in pairs(case)]
    return np.array(ours), np.array(ref)


# =============================================================================
# Population measures (all N neurons)
# =============================================================================

def binned_rate(case):
    """Population rate in 1 ms bins. Reference: Elephant st.time_histogram
    (output='rate')."""
    _, ours = binned_rate_monitor(as_monitor(case.trains), N, BIN_RATE, 0.0, T)
    ref = st.time_histogram([as_neo(t) for t in case.trains],
                            bin_size=BIN_RATE * pq.s, t_start=0 * pq.s,
                            t_stop=T * pq.s, output='rate')
    return ours, ref.rescale('Hz').magnitude.ravel()


def kernel_rate(case):
    """Population rate smoothed by a Gaussian kernel (h = 2 ms, cut at
    4h). Reference: Elephant st.instantaneous_rate (GaussianKernel,
    cutoff=4), averaged over the neurons."""
    _, ours = kernel_rate_monitor(as_monitor(case.trains), N, H, 0.0, T)
    ref = elephant_rate(case.trains, kernels.GaussianKernel(sigma=H * pq.s),
                        cutoff=4.0)
    return ours, ref


def synchrony_index(case):
    """Synchrony index chi of the spike trains filtered by a Gaussian
    kernel (h = 2 ms). Reference (no toolkit function: "own code" in
    Table 1.4): each neuron filtered by Elephant st.instantaneous_rate, then
    the Golomb-Rinzel formula written out, chi^2 = var(mean_i u_i) /
    mean_i var(u_i), with the variances taken 4h away from the edges as our
    definition states."""
    ours = synchrony_index_monitor(as_monitor(case.trains), N, H, 0.0, T)
    inside = slice(int(np.ceil(4 * H / DT)), -int(np.ceil(4 * H / DT)))
    total, var_sum = 0.0, 0.0
    for train in case.trains:
        u = elephant_rate([train], kernels.GaussianKernel(sigma=H * pq.s),
                          cutoff=4.0)[inside]
        total = total + u
        var_sum += u.var()
    ref = np.sqrt((total / N).var() / (var_sum / N))
    return np.array([ours]), np.array([ref])


def filtered_signals(case):
    """Stand-ins for membrane potentials: each neuron's spike train filtered
    by a causal exponential (tau = 10 ms) with Elephant, sampled every
    1 ms; shape (N, n_samples)."""
    kernel = kernels.ExponentialKernel(sigma=TAU_SIGNAL * pq.s)
    return np.array([elephant_rate([t], kernel, cutoff=30.0,
                                   sampling=DT_SIGNAL, center=False)
                     for t in case.trains])


def synchrony_index_signals(case):
    """chi of continuous signals, through the membrane-potential function
    (synchrony_index_voltage_monitor). Input: filtered_signals. Reference:
    the Golomb-Rinzel formula written out, on the same samples
    (t >= 0.2 s, after the filter onset)."""
    u = filtered_signals(case)
    monitor = SimpleNamespace(t=np.arange(u.shape[1]) * DT_SIGNAL * second,
                              v=u * mV, record=np.arange(N))
    ours = synchrony_index_voltage_monitor(monitor, t_start=T_SKIP)
    u = u[:, int(round(T_SKIP / DT_SIGNAL)):]
    ref = np.sqrt(u.mean(axis=0).var() / u.var(axis=1).mean())
    return np.array([ours]), np.array([ref])


def autocovariance_check(case):
    """Autocovariance of the population rate, lags 0 .. 100 ms. Reference:
    statsmodels acovf (adjusted=False: divided by n, mean removed)."""
    x, _, _ = signals(case)
    _, ours = autocovariance(x, BIN_RATE, MAX_LAG)
    ref = acovf(x, adjusted=False, demean=True, fft=True,
                nlag=int(round(MAX_LAG / BIN_RATE)))
    return ours, ref


def psd_welch(case):
    """PSD of the population rate by Welch (1 s Hann segments, 50%
    overlap). Reference: Elephant spec.welch_psd."""
    x, _, _ = signals(case)
    _, ours = psd(x, BIN_RATE, SEGMENT)
    _, ref = spec.welch_psd(x, fs=1 / BIN_RATE,
                            len_segment=int(round(SEGMENT / BIN_RATE)),
                            overlap=0.5)
    return ours, np.asarray(ref)


def psd_multitaper(case):
    """PSD of the population rate by the multitaper method (W = 1 Hz, so
    2TW - 1 = 39 tapers). Reference: Elephant spec.multitaper_psd, given the
    mean-removed signal (it does not remove the mean itself). Elephant
    doubles the Nyquist bin, ours does not (as scipy.signal.welch): the
    Nyquist bin is left out. Remaining difference: Elephant uses periodic
    Slepian tapers (dpss(sym=False)), ours symmetric ones (sym=True)."""
    x, _, _ = signals(case)
    _, ours = multitaper_psd(x, BIN_RATE, MT_W)
    nw = T * MT_W
    _, ref = spec.multitaper_psd(x - x.mean(), fs=1 / BIN_RATE, nw=nw,
                                 num_tapers=int(np.floor(2 * nw)) - 1)
    return ours[:-1], np.asarray(ref).ravel()[:-1]


def welch_input(case):
    """The Welch PSD of the population rate (scipy.signal.welch), the input
    of the spectral entropy and of f_peak, shared by ours and the
    reference."""
    x, _, _ = signals(case)
    return welch(x, fs=1 / BIN_RATE, nperseg=int(round(SEGMENT / BIN_RATE)))


def peak_frequency_check(case):
    """Dominant frequency f_peak in 5-495 Hz. Reference: specparam
    (formerly FOOOF) SpectralModel, the centre frequency of its strongest
    peak; NaN if it finds no peak or cannot fit. Ours returns a bin of the
    PSD (1 Hz apart), specparam the centre of a fitted Gaussian."""
    f, S = welch_input(case)
    ours = peak_frequency(f, S, *F_RANGE)
    ref = np.nan
    try:
        model = SpectralModel(aperiodic_mode='fixed', verbose=False)
        model.fit(f, S, list(F_RANGE))
        peaks = np.atleast_2d(model.results.get_params('periodic'))
        if peaks.size and np.all(np.isfinite(peaks)):
            ref = peaks[np.argmax(peaks[:, 1]), 0]
    except Exception:          # e.g. zero power somewhere: log10(0)
        pass
    return np.array([ours]), np.array([ref])


def spectral_entropy_check(case):
    """Normalized spectral entropy over all frequency bins (0-500 Hz).
    Reference: antropy.spectral_entropy(method='welch', normalize=True),
    on the population rate itself."""
    x, _, _ = signals(case)
    f, S = welch_input(case)
    ours = spectral_entropy(f, S)
    ref = antropy.spectral_entropy(x, sf=1 / BIN_RATE, method='welch',
                                   nperseg=int(round(SEGMENT / BIN_RATE)),
                                   normalize=True)
    return np.array([ours]), np.array([ref])


def elephant_phase(x):
    """Phase of x (sampled every BIN_RATE) with Elephant: sig.butter
    (4th order, zero-phase sosfiltfilt, as ours) and sig.hilbert without
    padding (as ours; Elephant pads to the next power of 2 by default)."""
    signal = neo.AnalogSignal(x[:, None], units='Hz',
                              sampling_period=BIN_RATE * pq.s,
                              t_start=0 * pq.s)
    filtered = sig.butter(signal, highpass_frequency=PLV_BAND[0] * pq.Hz,
                          lowpass_frequency=PLV_BAND[1] * pq.Hz, order=4,
                          filter_function='sosfiltfilt')
    return sig.hilbert(filtered, padding='none')


def spike_plv(case):
    """PLV of each of the first N_SINGLE neurons to the phase of the rate
    of the other half of the population (neurons N/2 .. N-1), so that a
    neuron's own spikes are not in the signal. Band 120-160 Hz.

    Reference: Elephant sig.butter + sig.hilbert + ph.spike_triggered_phase
    + ph.mean_phase_vector. spike_triggered_phase takes the sample
    int((t - t0) / dt), which for a spike exactly on a sample time can
    round down to the previous sample (e.g. 0.595 / 0.005 = 118.99...); the
    spike times given to Elephant are therefore moved by DT / 4, which
    keeps every spike in the same sample but off the boundary."""
    _, _, second_half = signals(case)
    trains = case.trains[:N_SINGLE]
    ours = plv_monitor(as_monitor(trains), N_SINGLE, second_half, BIN_RATE,
                       0.0, T, PLV_BAND)
    hilbert = elephant_phase(second_half)
    phases, _, _ = ph.spike_triggered_phase(
        hilbert, [as_neo(t, shift=DT / 4) for t in trains], interpolate=False)
    ref = [ph.mean_phase_vector(np.asarray(p).ravel())[1] for p in phases]
    return ours, np.array(ref)


def continuous_plv(case):
    """PLV between the rates of the two halves of the population, band
    120-160 Hz, averaged over time. Reference: Elephant sig.butter +
    sig.hilbert for the phases, then ph.phase_locking_value, which averages
    over trials: the time samples are passed as the trials."""
    _, first, second_half = signals(case)
    ours = plv_signal_pair(first, second_half, 1 / BIN_RATE, PLV_BAND)
    phase_1 = np.angle(elephant_phase(first).magnitude)
    phase_2 = np.angle(elephant_phase(second_half).magnitude)
    ref = ph.phase_locking_value(phase_1, phase_2)[0]
    return np.array([ours]), np.array([ref])


def coherence_check(case):
    """Coherence between the rates of the two halves of the population
    (Welch, 1 s segments). Reference: Elephant spec.welch_coherence."""
    _, first, second_half = signals(case)
    _, ours = our_coherence(first, second_half, BIN_RATE, SEGMENT)
    ref = spec.welch_coherence(first, second_half, fs=1 / BIN_RATE,
                               len_segment=int(round(SEGMENT / BIN_RATE)),
                               overlap=0.5)[1]
    return ours, np.asarray(ref)


# =============================================================================
# LFP proxies
# =============================================================================

def lfp_phenomenological(case):
    """L = w_E S_E + w_I S_I, the E and I population spike trains filtered
    by causal exponentials of unit area (tau_E = 5 ms, tau_I = 10 ms).
    Reference (no toolkit function): Elephant st.instantaneous_rate with an
    ExponentialKernel, not centred (causal), cutoff 30 tau so that the
    kernel is not cut (Elephant's default cutoff of 5 tau drops 0.7% of
    its area)."""
    ours, _, _, _ = phenomenological_lfp(network_result(case), TAU_E, TAU_I,
                                         W_E, W_I)
    S_E = elephant_rate(case.trains[:NE],
                        kernels.ExponentialKernel(sigma=TAU_E * pq.s),
                        cutoff=30.0, center=False)
    S_I = elephant_rate(case.trains[NE:],
                        kernels.ExponentialKernel(sigma=TAU_I * pq.s),
                        cutoff=30.0, center=False)
    return ours, W_E * S_E + W_I * S_I


def lfp_network(case):
    """A small network for the synaptic-current proxy: the first LFP_N
    neurons of the case (80% E, 20% I), random synapses with probability
    LFP_P (fixed seed), and only the spikes before LFP_T - delay, so that
    every spike reaches its targets inside the recording."""
    rng = np.random.default_rng(1)
    n_E = 4 * LFP_N // 5
    trains = [t[t < LFP_T - LFP_D] for t in case.trains[:LFP_N]]

    def synapses(n_pre):
        pre, post = np.nonzero(rng.random((n_pre, LFP_N)) < LFP_P)
        return SimpleNamespace(i=pre, j=post, source=SimpleNamespace(N=n_pre))

    n_steps = int(round(LFP_T / DT))
    clock = SimpleNamespace(t=np.arange(n_steps) * DT * second,
                            clock=SimpleNamespace(dt=DT * second))
    return dict(spE=as_monitor(trains[:n_E]), spI=as_monitor(trains[n_E:]),
                NE=n_E, NI=LFP_N - n_E, S_E=synapses(n_E),
                S_I=synapses(LFP_N - n_E), J=LFP_J * mV, g=LFP_G,
                D=LFP_D * second, synapse='delta', rateE=clock)


def lfp_synaptic(case):
    """Synaptic-current proxy |I_E| + |I_I| (w_E = 1, w_I = -1), averaged
    over all neurons of lfp_network. Reference (no toolkit function): the
    same spikes replayed through real Brian 2 Synapses (SpikeGeneratorGroup
    -> Synapses with the same delay and weights), recording what arrives
    at every neuron in every time step."""
    result = lfp_network(case)
    ours, _ = lfp_proxy(result, w_E=1.0, w_I=-1.0, n_sample=None)

    b2.prefs.codegen.target = 'numpy'
    b2.defaultclock.dt = DT * second

    def generator(monitor, n):
        return b2.SpikeGeneratorGroup(n, monitor.i, monitor.t)

    G_E = generator(result['spE'], result['NE'])
    G_I = generator(result['spI'], result['NI'])
    targets = b2.NeuronGroup(LFP_N, 'arriving_E : volt\narriving_I : volt')
    targets.run_regularly('arriving_E = 0*mV\narriving_I = 0*mV', when='start')
    syn_E = b2.Synapses(G_E, targets, on_pre='arriving_E_post += J_E',
                        delay=LFP_D * second, namespace={'J_E': LFP_J * mV})
    syn_E.connect(i=result['S_E'].i, j=result['S_E'].j)
    syn_I = b2.Synapses(G_I, targets, on_pre='arriving_I_post += J_I',
                        delay=LFP_D * second,
                        namespace={'J_I': -LFP_G * LFP_J * mV})
    syn_I.connect(i=result['S_I'].i, j=result['S_I'].j)
    record = b2.StateMonitor(targets, ['arriving_E', 'arriving_I'],
                             record=True, when='end')
    b2.Network(G_E, G_I, targets, syn_E, syn_I, record).run(LFP_T * second)
    step_ms = DT * 1e3
    ref = ((record.arriving_E / mV) - (record.arriving_I / mV)).mean(axis=0)
    return ours, ref / step_ms


def lfp_rate(case):
    """Whole-network rate smoothed by a Gaussian (sigma = 2 ms), compared
    4 sigma away from the edges (scipy.ndimage reflects the signal there,
    Elephant pads with zeros). Reference: Elephant st.instantaneous_rate
    (GaussianKernel, cutoff=4). scipy.ndimage.gaussian_filter1d, which ours
    uses, rescales the kernel cut at 4 sigma to unit sum; Elephant does not
    (it loses 2 Phi(-4) = 6e-5 of the area)."""
    ours, _ = lfp_rate_proxy(network_result(case), H)
    ref = elephant_rate(case.trains, kernels.GaussianKernel(sigma=H * pq.s),
                        cutoff=4.0)
    inside = slice(int(np.ceil(4 * H / DT)), -int(np.ceil(4 * H / DT)))
    return ours[inside], ref[inside]


# =============================================================================
# The numbers shown in the matrix (summaries of the outputs above)
# =============================================================================

def mean(values, case):
    return np.nanmean(values)


def single(values, case):
    return values[0]


def short_isi_fraction(counts, case):
    """Fraction of the ISIs shorter than half the mean ISI, 1/(2 NU)."""
    return counts[:int(round(0.5 / NU / ISI_BIN))].sum() / counts.sum()


def zero_lag_ccg(R, case):
    """Normalized correlogram in a 1 ms bin centred on zero lag: the mean
    of the DT-wide lags in [-0.5, 0.5) ms, averaged over the pairs."""
    K = int(round(CCG_MAX_LAG / DT))
    half = int(round(CCG_WINDOW / 2 / DT))
    return R[:, K - half:K + half].mean()


def per_spike_vp(d, case):
    """d_VP / (n_A + n_B), averaged over the pairs: 0 = identical, 1 = no
    spike matched by a shift."""
    counts = np.array([len(a) + len(b) for a, b in pairs(case)])
    return np.mean(d / counts)


def per_spike_vr(d, case):
    """d_vR / sqrt(mean spike count), averaged over the pairs: 1 for
    independent Poisson trains (van Rossum 2001 normalization)."""
    counts = np.array([(len(a) + len(b)) / 2 for a, b in pairs(case)])
    return np.mean(d / np.sqrt(counts))


def binned_fano(r, case):
    """Population Fano factor Var(r) N dt / mean(r): 1 for independent
    Poisson neurons."""
    return r.var() * N * BIN_RATE / r.mean()


def smoothed_fano(r, case):
    """Var(r_h) / (mean(r_h) / (2 sqrt(pi) h N)): 1 for independent Poisson
    neurons (a Gaussian kernel of width h has int K^2 = 1/(2 sqrt(pi) h))."""
    return r.var() * N * 2 * np.sqrt(np.pi) * H / r.mean()


def kernel_fano(r, case):
    """smoothed_fano 4h away from the edges, where the kernel is cut."""
    edge = int(np.ceil(4 * H / DT))
    return smoothed_fano(r[edge:-edge], case)


def rhythm_period(C, case):
    """Period (ms) from oscillation_period: the first autocovariance peak
    after the first zero crossing, NaN if lower than MIN_HEIGHT C(0)."""
    lags = np.arange(len(C)) * BIN_RATE
    return oscillation_period(lags, C, MIN_HEIGHT)[0] * 1e3


def floor_ratio(S, df):
    """Mean PSD over 200-400 Hz (bins df Hz apart) in units of the
    one-sided shot-noise floor 2 nu / N of independent Poisson neurons."""
    f = np.arange(len(S)) * df
    band = (f >= 200) & (f <= 400)
    return S[band].mean() / (2 * NU / N)


def floor_ratio_welch(S, case):
    return floor_ratio(S, 1 / SEGMENT)


def floor_ratio_multitaper(S, case):
    return floor_ratio(S, 1 / T)


def coherence_at_f0(C, case):
    """Coherence at 140 Hz (1 s segments: bin 140)."""
    return C[140]


def lfp_variance(L, case):
    """Var(L) for t >= 0.1 s (after the onset of the filters), in units of
    the variance for independent Poisson neurons at rate NU."""
    def kernel_product(tau_1, tau_2):     # sum_k k1(k dt) k2(k dt) dt
        return (DT / (tau_1 * tau_2)) / (1 - np.exp(-DT / tau_1 - DT / tau_2))
    poisson = NU * (W_E ** 2 * kernel_product(TAU_E, TAU_E) / NE
                    + W_I ** 2 * kernel_product(TAU_I, TAU_I) / (N - NE))
    return L[int(round(0.1 / DT)):].var() / poisson


def delivered_fraction(L, case):
    """Synaptic events delivered / synaptic events sent: sum over time and
    neurons of |input| / J, over sum over spikes of out-degree (times g for
    I spikes). 1 if every spike reaches each target once."""
    result = lfp_network(case)
    sent = 0.0
    for monitor, syn, weight in ((result['spE'], result['S_E'], 1.0),
                                 (result['spI'], result['S_I'], LFP_G)):
        out_degree = np.bincount(syn.i, minlength=syn.source.N)
        sent += weight * out_degree[monitor.i].sum()
    delivered = L.sum() * (DT * 1e3) * LFP_N / LFP_J
    return delivered / sent


# =============================================================================
# The list of checks: one row of the matrix each
# =============================================================================

@dataclass
class Check:
    key: str                  # short name, used in expected.py and the CSV
    label: str                # row label in the figure
    group: str                # level of description
    compute: Callable         # case -> (ours, reference)
    summary: Callable         # (output, case) -> the number in the matrix
    reference: str            # the reference (st., corr., dis., spec., ph. =
                              # Elephant modules, as in Table 1.4)
    rtol: float = 1e-9        # agreement required with the reference ...
    atol: float = 0.0         # ... |ours - ref| <= atol + rtol * max|ref|
    convention: str = ''      # why the tolerance is larger than 1e-9, if it is
    axis: str = ''            # 'regularity' or 'synchrony': what it should separate
    increases_with: str = ''  # 'irregularity', 'synchrony' or 'asynchrony'
    compare_on: tuple = None  # cases where the reference applies (None = all)


REGULARITY, SYNCHRONY = 'regularity', 'synchrony'

CHECKS = [
    # single neuron
    Check('rate', r'Firing rate $\nu$ (Hz)', 'Single neuron', firing_rate,
          mean, 'st.mean_firing_rate'),
    Check('isi_hist', r'ISI histogram: P(ISI $<$ 25 ms)', 'Single neuron',
          isi_histogram, short_isi_fraction, 'st.isi + np.histogram',
          axis=REGULARITY, increases_with='irregularity'),
    Check('cv_isi', r'CV$_\mathrm{ISI}$', 'Single neuron', cv_isi, mean,
          'st.cv(st.isi), ddof=1', axis=REGULARITY,
          increases_with='irregularity'),
    Check('cv2', r'CV$_2$', 'Single neuron', cv2, mean, 'st.cv2',
          axis=REGULARITY, increases_with='irregularity'),
    Check('lv', r'$L_V$', 'Single neuron', lv, mean, 'st.lv',
          axis=REGULARITY, increases_with='irregularity'),
    # pairwise
    Check('ccg', r'CCG at $\tau$ = 0 (1 ms; 1 = chance)', 'Pairwise',
          cross_correlogram, zero_lag_ccg,
          'corr.cross_correlation_histogram', axis=SYNCHRONY,
          increases_with='synchrony'),
    Check('pearson', r'Pearson $\rho$ ($\Delta t$ = 5 ms)', 'Pairwise',
          pearson, mean, 'corr.correlation_coefficient',
          axis=SYNCHRONY, increases_with='synchrony'),
    Check('sttc', r'STTC ($\Delta$ = 5 ms)', 'Pairwise', sttc, mean,
          'corr.spike_time_tiling_coefficient', axis=SYNCHRONY,
          increases_with='synchrony'),
    Check('vp', r'VP / $(n_A+n_B)$ ($q$ = 100 s$^{-1}$)', 'Pairwise',
          victor_purpura, per_spike_vp, 'dis.victor_purpura_distance',
          axis=SYNCHRONY, increases_with='asynchrony'),
    Check('vr', r'$d_\mathrm{vR}/\sqrt{\bar n}$ ($\tau$ = 10 ms)', 'Pairwise',
          van_rossum, per_spike_vr,
          r'dis.van_rossum_distance / $\sqrt{2}$', axis=SYNCHRONY,
          increases_with='asynchrony'),
    Check('isi_distance', r'ISI-distance $D_I$', 'Pairwise', isi_distance,
          mean, 'PySpike isi_distance'),
    Check('spike_distance', r'SPIKE-distance $D_S$', 'Pairwise',
          spike_distance, mean, 'PySpike spike_distance', axis=SYNCHRONY,
          increases_with='asynchrony'),
    # population
    Check('binned_rate', r'Binned rate (1 ms): Fano $F_\mathrm{pop}$',
          'Population', binned_rate, binned_fano, 'st.time_histogram',
          axis=SYNCHRONY, increases_with='synchrony'),
    Check('kernel_rate', r'Kernel rate ($h$ = 2 ms): Fano', 'Population',
          kernel_rate, kernel_fano, 'st.instantaneous_rate',
          axis=SYNCHRONY, increases_with='synchrony'),
    Check('chi', r'$\chi$ (spikes, $h$ = 2 ms)', 'Population',
          synchrony_index, single, 'st.instantaneous_rate + formula',
          axis=SYNCHRONY, increases_with='synchrony'),
    Check('chi_signals', r'$\chi$ (signals, as $V_m$)', 'Population',
          synchrony_index_signals, single, 'formula (NumPy)', axis=SYNCHRONY,
          increases_with='synchrony'),
    Check('autocov', r'Autocovariance: period (ms)', 'Population',
          autocovariance_check, rhythm_period, 'statsmodels acovf'),
    Check('psd_welch', r'PSD Welch: 200–400 Hz / $(2\nu/N)$', 'Population',
          psd_welch, floor_ratio_welch, 'spec.welch_psd'),
    Check('psd_multitaper', r'PSD multitaper: idem', 'Population',
          psd_multitaper, floor_ratio_multitaper,
          'spec.multitaper_psd', rtol=0.01,
          convention='periodic vs symmetric Slepian tapers'),
    # f_peak is compared only where there is a peak to find. specparam
    # cannot fit the antiphase spectrum: its power is exactly 0 between the
    # harmonics, and specparam works on log10(power).
    Check('f_peak', r'$f_\mathrm{peak}$ (Hz)', 'Population',
          peak_frequency_check, single, 'specparam SpectralModel', rtol=0.0,
          atol=1.0, convention='PSD bin vs fitted peak centre (1 Hz bins)',
          compare_on=('rhythmic', 'sync_regular')),
    Check('spectral_entropy', r'Spectral entropy $H_S$ (0–500 Hz)',
          'Population', spectral_entropy_check, single,
          'antropy.spectral_entropy', axis=SYNCHRONY,
          increases_with='asynchrony'),
    Check('spike_plv', r'Spike–population PLV', 'Population', spike_plv,
          mean, 'ph.spike_triggered_phase', axis=SYNCHRONY,
          increases_with='synchrony'),
    # continuous signals
    Check('lfp_phenomenological', r'LFP proxy (filtered spikes): Var',
          'Continuous signals', lfp_phenomenological, lfp_variance,
          'st.instantaneous_rate (exp. kernel)', axis=SYNCHRONY,
          increases_with='synchrony'),
    Check('lfp_synaptic', r'LFP proxy (synaptic currents): delivered',
          'Continuous signals', lfp_synaptic, delivered_fraction,
          'Brian 2 synapses (replay)'),
    Check('lfp_rate', r'LFP proxy (smoothed rate): Fano',
          'Continuous signals', lfp_rate, smoothed_fano,
          'st.instantaneous_rate', rtol=1e-4,
          convention='kernel rescaled to unit sum by scipy.ndimage',
          axis=SYNCHRONY, increases_with='synchrony'),
    Check('coherence', r'Coherence of halves at 140 Hz', 'Continuous signals',
          coherence_check, coherence_at_f0, 'spec.welch_coherence',
          axis=SYNCHRONY, increases_with='synchrony'),
    Check('continuous_plv', r'Continuous PLV of halves', 'Continuous signals',
          continuous_plv, single, 'ph.phase_locking_value',
          axis=SYNCHRONY, increases_with='synchrony'),
]
