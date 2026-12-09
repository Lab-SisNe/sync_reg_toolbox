"""
Every measure of sync_reg_toolbox/measures/ next to its reference
implementation.

For each measure there is one function,
compute(case) -> (sync_reg, reference), that applies the code from this
toolbox and the reference to exactly the same input (the same spike
trains, pairs or signal) and returns two arrays of the same shape. The
references are Elephant and PySpike and, for measures these
toolkits do not provide, statsmodels, antropy, specparam, neurolib
(Kuramoto order parameter), Spynal (PPC), PyRASA and NeuroDSP (aperiodic
exponent, spectral prominence). The Welch PSD and the coherence are
compared with Matplotlib's mlab instead of Elephant, which calls the same
SciPy functions as the toolbox. The synchrony index chi and the
synaptic-current LFP proxy have no reference implementation: their compute
returns None as reference.

Where the reference uses a different convention, the reference is called
with the option that matches the toolbox's definition (e.g. ddof=1), or its
output is converted exactly, and the docstring says so. The LFP proxies and the
spike-population PLV are the exception: there Elephant keeps its defaults
(apart from a causal, non-centred kernel for the filtered-spikes proxy), and
the remaining differences are shown. The toolbox functions are called as
they are.

At the end, CHECKS lists all of them with the number shown in the matrix
(the summary).
"""

import logging
import warnings
from dataclasses import dataclass
from typing import Callable

import neo
import numpy as np
import quantities as pq
from scipy.signal import welch

from cases import DT, N, NU, T

# --- toolbox implementations (the code under test) -----------------------
# Several take the name of the check that uses them below, so they are
# imported as sync_reg_<name>.
from sync_reg_toolbox.measures.aperiodic import (
    aperiodic_exponent, spectral_prominence)
from sync_reg_toolbox.measures.autocovariance import (
    autocovariance, oscillation_period)
from sync_reg_toolbox.measures.coherence import coherence as sync_reg_coherence
from sync_reg_toolbox.measures.CV2 import cv2_population
from sync_reg_toolbox.measures.cross_correlation import (
    cross_correlogram as sync_reg_cross_correlogram)
from sync_reg_toolbox.measures.FF import fano_factor_population
from sync_reg_toolbox.measures.FR import firing_rate_population
from sync_reg_toolbox.measures.ISI_CV import isi_cv_population
from sync_reg_toolbox.measures.ISI_hist import (
    isi_histogram as sync_reg_isi_histogram)
from sync_reg_toolbox.measures.kuramoto import kuramoto_profile
from sync_reg_toolbox.measures.LFP import (
    lfp_proxy, lfp_rate_proxy, phenomenological_lfp)
from sync_reg_toolbox.measures.LV import lv_population
from sync_reg_toolbox.measures.pearson import pearson as sync_reg_pearson
from sync_reg_toolbox.measures.PLV import plv_population, plv_signal_pair
from sync_reg_toolbox.measures.pop_rate import (
    binned_rate as sync_reg_binned_rate)
from sync_reg_toolbox.measures.pop_rate_kernel import (
    kernel_rate as sync_reg_kernel_rate)
from sync_reg_toolbox.measures.PPC import ppc_pairs, ppc_population
from sync_reg_toolbox.measures.PSD import multitaper_psd, peak_frequency, psd
from sync_reg_toolbox.measures.spectral_entropy import spectral_entropy
from sync_reg_toolbox.measures.ISI_distance import (
    isi_distance as sync_reg_isi_distance)
from sync_reg_toolbox.measures.SPIKE_distance import (
    spike_distance as sync_reg_spike_distance)
from sync_reg_toolbox.measures.STTC import sttc as sync_reg_sttc
from sync_reg_toolbox.measures.synchrony_index import (
    synchrony_index as sync_reg_synchrony_index, synchrony_index_voltage)
from sync_reg_toolbox.measures.van_rossum import (
    van_rossum as sync_reg_van_rossum)
from sync_reg_toolbox.measures.victor_purpura import (
    victor_purpura as sync_reg_victor_purpura)
from sync_reg_toolbox.helpers.trains import binned_counts
from sync_reg_toolbox.network.brian_data import network_rate

# --- reference implementations --------------------------------------------
import antropy
import pyspike
from elephant import conversion as conv
from elephant import kernels
from elephant import phase_analysis as ph
from elephant import signal_processing as sig
from elephant import spectral as spec
from elephant import spike_train_correlation as corr
from elephant import spike_train_dissimilarity as dis
from elephant import statistics as st
from matplotlib import mlab
from neurodsp.aperiodic import fit_irasa
from neurolib.utils.functions import kuramoto as neurolib_kuramoto
from pyrasa import irasa
from specparam import SpectralModel
from spynal.sync.phasesync import spike_field_ppc
from statsmodels.tsa.stattools import acovf

logging.getLogger('elephant').setLevel(logging.ERROR)
warnings.filterwarnings('ignore')

# --- parameters of the measures ---------------------------------------------
N_SINGLE = 100          # neurons used for the single-neuron measures
N_PAIRS = 50            # pairs (0, 1), (2, 3), ... for the pairwise measures
ISI_BIN, ISI_MAX = 1e-3, 1.0     # s, ISI histogram
BIN_FANO = 0.1          # s, counting window of the Fano factor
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
TAU_APERIODIC = 10e-3   # s, exponential filter of the rate whose aperiodic exponent is fitted
APERIODIC_RANGE = (1.0, 200.0)  # Hz, range of the aperiodic fits and of the spectral prominence
PLV_BAND = (120.0, 160.0)       # Hz, band-pass before the Hilbert transform (PLV, PPC)
PPC_EDGE = 0.1          # s, spikes this close to either end are left out of the PPC
PLV_EDGE = 0.1          # s, samples this close to either end are left out of the continuous PLV
T_KURAMOTO = 0.5        # s, the Kuramoto window starts and ends this far from the ends
TAU_E, TAU_I, W_E, W_I = 5e-3, 10e-3, 1.0, 0.5   # phenomenological LFP proxy
NE = 4 * N // 5         # the first 80% of the neurons are "excitatory" (LFP proxies)
LFP_N, LFP_T = 100, 5.0         # neurons and duration (s) of the synaptic-current proxy
LFP_P, LFP_J, LFP_G, LFP_D = 0.1, 0.1, 5.0, 2e-3  # connection prob., J (mV), g, delay (s)


# --- adapters: the same spike trains in the format each code expects -------
# (sync_reg takes the list of spike-time arrays of the case as it is)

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
    is the input signal, shared by sync_reg and the reference."""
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


def step_rate(trains, dt=DT):
    """Rate of a population in bins of one step dt: spikes per step /
    (number of neurons * dt), in Hz, as a Brian PopulationRateMonitor
    records it."""
    n_steps = int(round(T / dt))
    steps = np.round(np.concatenate(trains) / dt).astype(int)
    return np.bincount(steps, minlength=n_steps) / (len(trains) * dt)


def case_network_rate(case):
    """Rate of the whole population in bins of DT, built as for the Brunel
    network (sync_reg_toolbox.network.brian_data): from the rates of the first
    NE neurons (the E population) and of the others (the I population)."""
    E, I = case.trains[:NE], case.trains[NE:]
    return network_rate(step_rate(E), step_rate(I), len(E), len(I))


def mlab_options(sampling):
    """Options of matplotlib.mlab.psd and mlab.cohere that reproduce the
    Welch estimate of the toolbox (scipy.signal.welch with its defaults):
    segments of SEGMENT seconds overlapping by half, the mean of each
    removed, and a periodic Hann window (mlab's own window_hanning is
    symmetric)."""
    n = int(round(SEGMENT / sampling))
    return dict(NFFT=n, Fs=1 / sampling, noverlap=n // 2,
                window=np.hanning(n + 1)[:-1], detrend='mean')


def elephant_rate(trains, kernel, cutoff=5.0, sampling=DT, center=True):
    """Elephant's kernel-smoothed rate, averaged over the trains (Hz).
    cutoff=5.0 and center=True are Elephant's defaults."""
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
    sync_reg = firing_rate_population(trains, 0.0, T, dt=DT)
    ref = [st.mean_firing_rate(as_neo(t)).rescale('Hz').magnitude.item()
           for t in trains]
    return sync_reg, np.array(ref)


def isi_histogram(case):
    """Pooled ISI histogram (1 ms bins). Reference: Elephant st.isi, then
    np.histogram. The ISIs are whole numbers of DT steps, so sync_reg bins
    them in whole steps (dt=DT); np.histogram gets the edges moved half a
    step down, between grid points, where float rounding cannot move an
    ISI across an edge."""
    trains = case.trains[:N_SINGLE]
    edges, sync_reg = sync_reg_isi_histogram(trains, ISI_BIN, max_isi=ISI_MAX,
                                        dt=DT)
    isis = np.concatenate([st.isi(as_neo(t)).rescale('s').magnitude
                           for t in trains])
    ref, _ = np.histogram(isis, bins=edges - DT / 2)
    return sync_reg, ref


def cv_isi(case):
    """CV of the ISIs. Reference: Elephant st.cv(st.isi(train), ddof=1).
    Elephant's default (ddof=0) divides the variance by n, sync_reg by
    n - 1."""
    trains = case.trains[:N_SINGLE]
    sync_reg = isi_cv_population(trains, dt=DT)
    ref = [st.cv(st.isi(as_neo(t)).magnitude, ddof=1) for t in trains]
    return sync_reg, np.array(ref)


def cv2(case):
    """CV2. Reference: Elephant st.cv2(st.isi(train))."""
    trains = case.trains[:N_SINGLE]
    sync_reg = cv2_population(trains, dt=DT)
    ref = [st.cv2(st.isi(as_neo(t)).magnitude) for t in trains]
    return sync_reg, np.array(ref)


def lv(case):
    """L_V. Reference: Elephant st.lv(st.isi(train))."""
    trains = case.trains[:N_SINGLE]
    sync_reg = lv_population(trains, dt=DT)
    ref = [st.lv(st.isi(as_neo(t)).magnitude) for t in trains]
    return sync_reg, np.array(ref)


def fano_factor(case):
    """Fano factor of the spike counts in the 200 windows of 100 ms.
    Reference: Elephant st.fanofactor, given the windows of one neuron as
    its list of spike trains (cut with neo's time_slice). time_slice keeps
    both ends of a window, so the windows are moved half a time step back:
    on the DT grid they then hold the same spikes as [t_k, t_k + w).
    st.fanofactor divides the variance by n, sync_reg by n - 1 (as CV_ISI):
    its values are multiplied by n / (n - 1), an exact conversion."""
    trains = case.trains[:N_SINGLE]
    sync_reg = fano_factor_population(trains, BIN_FANO, 0.0, T, dt=DT)
    n = int(round(T / BIN_FANO))
    starts = np.arange(n) * BIN_FANO - DT / 2
    ref = []
    for t in trains:
        train = as_neo(t)
        windows = [train.time_slice(a * pq.s, (a + BIN_FANO) * pq.s)
                   for a in starts]
        ref.append(st.fanofactor(windows) * n / (n - 1))
    return sync_reg, np.array(ref)


# =============================================================================
# Pairwise measures (the pairs (0, 1), (2, 3), ...)
# =============================================================================

def cross_correlogram(case):
    """Cross-correlogram, normalized by nu_a nu_b (1 - |tau|/T) (1 = chance).
    Reference: Elephant corr.cross_correlation_histogram.

    Elephant bins each train and then correlates the counts; sync_reg bins
    the spike-time differences. The two agree exactly when the bin is the time
    step DT, so both are computed with bins of DT; the matrix then reads
    the 10 lags in [-0.5, 0.5) ms, i.e. a 1 ms bin centred on zero."""
    K = int(round(CCG_MAX_LAG / DT))
    lags = np.arange(-K, K + 1) * DT
    sync_reg, ref = [], []
    for a, b in pairs(case):
        sync_reg.append(sync_reg_cross_correlogram(
            a, b, DT, CCG_MAX_LAG, 0.0, T, normalize=True, dt=DT)[1])
        binned = [conv.BinnedSpikeTrain(as_neo(x), bin_size=DT * pq.s,
                                        t_start=0 * pq.s, t_stop=T * pq.s)
                  for x in (a, b)]
        counts, _ = corr.cross_correlation_histogram(*binned, window=[-K, K])
        chance = (len(a) / T) * (len(b) / T) * (1 - np.abs(lags) / T)
        ref.append(counts.magnitude.ravel() / (T * DT) / chance)
    return np.array(sync_reg), np.array(ref)


def pearson(case):
    """Binned Pearson correlation (5 ms bins). Reference: Elephant
    corr.correlation_coefficient on a conv.BinnedSpikeTrain."""
    n_bins = int(round(T / BIN_PEARSON))
    sync_reg, ref = [], []
    for a, b in pairs(case):
        sync_reg.append(sync_reg_pearson(
            binned_counts(a, BIN_PEARSON, 0.0, n_bins, dt=DT),
            binned_counts(b, BIN_PEARSON, 0.0, n_bins, dt=DT)))
        binned = conv.BinnedSpikeTrain([as_neo(a), as_neo(b)],
                                       bin_size=BIN_PEARSON * pq.s,
                                       t_start=0 * pq.s, t_stop=T * pq.s)
        ref.append(corr.correlation_coefficient(binned)[0, 1])
    return np.array(sync_reg), np.array(ref)


def sttc(case):
    """STTC (Delta = 5 ms). Reference: Elephant
    corr.spike_time_tiling_coefficient. The spike times are on the DT grid,
    so sync_reg compares them in whole steps (dt=DT)."""
    sync_reg = [sync_reg_sttc(a, b, DELTA_STTC, 0.0, T, dt=DT)
                for a, b in pairs(case)]
    ref = [corr.spike_time_tiling_coefficient(as_neo(a), as_neo(b),
                                              dt=DELTA_STTC * pq.s)
           for a, b in pairs(case)]
    return np.array(sync_reg), np.array(ref)


def victor_purpura(case):
    """Victor-Purpura distance (q = 100/s). Reference: Elephant
    dis.victor_purpura_distance."""
    sync_reg = [sync_reg_victor_purpura(a, b, Q_VP) for a, b in pairs(case)]
    ref = [dis.victor_purpura_distance([as_neo(a), as_neo(b)],
                                       cost_factor=Q_VP * pq.Hz)[0, 1]
           for a, b in pairs(case)]
    return np.array(sync_reg), np.array(ref)


def van_rossum(case):
    """van Rossum distance (tau = 10 ms). Reference: Elephant
    dis.van_rossum_distance, which integrates to infinity (sync_reg is called
    with t_end=np.inf) and normalizes by 2/tau instead of 1/tau (van Rossum
    2001): its values are divided by sqrt(2), an exact conversion."""
    sync_reg = [sync_reg_van_rossum(a, b, TAU_VR, np.inf)
                for a, b in pairs(case)]
    ref = [dis.van_rossum_distance([as_neo(a), as_neo(b)],
                                   time_constant=TAU_VR * pq.s)[0, 1]
           / np.sqrt(2) for a, b in pairs(case)]
    return np.array(sync_reg), np.array(ref)


def isi_distance(case):
    """ISI-distance on [0, T]. Reference: PySpike isi_distance."""
    sync_reg = [sync_reg_isi_distance(a, b, 0.0, T) for a, b in pairs(case)]
    ref = [pyspike.isi_distance(as_pyspike(a), as_pyspike(b))
           for a, b in pairs(case)]
    return np.array(sync_reg), np.array(ref)


def spike_distance(case):
    """SPIKE-distance on [0, T]. Reference: PySpike spike_distance."""
    sync_reg = [sync_reg_spike_distance(a, b, 0.0, T) for a, b in pairs(case)]
    ref = [pyspike.spike_distance(as_pyspike(a), as_pyspike(b))
           for a, b in pairs(case)]
    return np.array(sync_reg), np.array(ref)


# =============================================================================
# Population measures (all N neurons)
# =============================================================================

def binned_rate(case):
    """Population rate in 1 ms bins. Reference: Elephant st.time_histogram
    (output='rate')."""
    _, sync_reg = sync_reg_binned_rate(case.trains, BIN_RATE, 0.0, T, dt=DT)
    ref = st.time_histogram([as_neo(t) for t in case.trains],
                            bin_size=BIN_RATE * pq.s, t_start=0 * pq.s,
                            t_stop=T * pq.s, output='rate')
    return sync_reg, ref.rescale('Hz').magnitude.ravel()


def kernel_rate(case):
    """Population rate smoothed by a Gaussian kernel (h = 2 ms, cut at
    4h). Reference: Elephant st.instantaneous_rate (GaussianKernel,
    cutoff=4), averaged over the neurons."""
    _, sync_reg = sync_reg_kernel_rate(case.trains, H, DT, 0.0, T)
    ref = elephant_rate(case.trains, kernels.GaussianKernel(sigma=H * pq.s),
                        cutoff=4.0)
    return sync_reg, ref


def synchrony_index(case):
    """Synchrony index chi of the spike trains filtered by a Gaussian
    kernel (h = 2 ms). No reference implementation."""
    sync_reg = sync_reg_synchrony_index(case.trains, H, DT, 0.0, T)
    return np.array([sync_reg]), None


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
    (synchrony_index_voltage), on filtered_signals from t = 0.2 s (after
    the filter onset). No reference implementation."""
    u = filtered_signals(case)
    t = np.arange(u.shape[1]) * DT_SIGNAL
    sync_reg = synchrony_index_voltage(t, u, t_start=T_SKIP)
    return np.array([sync_reg]), None


def kuramoto_check(case):
    """Kuramoto order parameter rho(t) of all N neurons, sampled every DT
    in [T_KURAMOTO, T - T_KURAMOTO). Reference: neurolib
    utils.functions.kuramoto, on one trace per neuron with a 1 at every
    spike and 0 elsewhere.

    neurolib finds the spikes as the peaks of each trace
    (scipy.signal.find_peaks) and ramps the phase linearly from 0 to 2 pi
    between consecutive peaks, as sync_reg; the first and the last sample of a
    trace count as peaks. To give it the same spikes and the same phases:
    - the traces are sampled every DT/2, with the spike of step k at sample
      2k: on the DT grid, two spikes of a neuron one step apart would form
      a flat peak of two samples, which find_peaks counts once;
    - distance=None and prominence=None, so that no peak is filtered out:
      the defaults (10 samples, 5) drop spikes closer than 10 samples and
      every peak of height 1;
    - its output is read every second sample, at the times k DT of sync_reg;
    - the window starts and ends T_KURAMOTO from the ends of the trains,
      where every neuron has fired before and fires after. Outside it the
      two differ by definition: sync_reg leaves a neuron out before its first
      and from its last spike, neurolib ramps its phase from the first
      sample of the trace and up to the last one."""
    t_end = T - T_KURAMOTO
    _, sync_reg = kuramoto_profile(case.trains, DT, T_KURAMOTO, t_end)
    traces = np.zeros((N, 2 * int(round(T / DT))))
    for j, train in enumerate(case.trains):
        traces[j, 2 * np.round(train / DT).astype(int)] = 1.0
    ref = neurolib_kuramoto(traces, distance=None, prominence=None)
    k0, k1 = int(round(T_KURAMOTO / DT)), int(round(t_end / DT))
    return sync_reg, ref[2 * k0:2 * k1:2]


def autocovariance_check(case):
    """Autocovariance of the population rate, lags 0 .. 100 ms. Reference:
    statsmodels acovf (adjusted=False: divided by n, mean removed)."""
    x, _, _ = signals(case)
    _, sync_reg = autocovariance(x, BIN_RATE, MAX_LAG)
    ref = acovf(x, adjusted=False, demean=True, fft=True,
                nlag=int(round(MAX_LAG / BIN_RATE)))
    return sync_reg, ref


def psd_welch(case):
    """PSD of the population rate by Welch (1 s Hann segments, 50%
    overlap). Reference: matplotlib.mlab.psd, a Welch estimate written
    independently of SciPy, with the options of mlab_options."""
    x, _, _ = signals(case)
    _, sync_reg = psd(x, BIN_RATE, SEGMENT)
    ref, _ = mlab.psd(x, **mlab_options(BIN_RATE))
    return sync_reg, ref


def psd_multitaper(case):
    """PSD of the population rate by the multitaper method (W = 1 Hz, so
    2TW - 1 = 39 tapers). Reference: Elephant spec.multitaper_psd, given the
    mean-removed signal (it does not remove the mean itself). Elephant
    doubles the Nyquist bin, sync_reg does not (as scipy.signal.welch): the
    Nyquist bin is left out. Remaining difference: Elephant uses periodic
    Slepian tapers (dpss(sym=False)), sync_reg symmetric ones (sym=True)."""
    x, _, _ = signals(case)
    _, sync_reg = multitaper_psd(x, BIN_RATE, MT_W)
    nw = T * MT_W
    _, ref = spec.multitaper_psd(x - x.mean(), fs=1 / BIN_RATE, nw=nw,
                                 num_tapers=int(np.floor(2 * nw)) - 1)
    return sync_reg[:-1], np.asarray(ref).ravel()[:-1]


def welch_input(case):
    """The Welch PSD of the population rate (scipy.signal.welch), the input
    of the spectral entropy and of f_peak, shared by sync_reg and the
    reference."""
    x, _, _ = signals(case)
    return welch(x, fs=1 / BIN_RATE, nperseg=int(round(SEGMENT / BIN_RATE)))


def peak_frequency_check(case):
    """Dominant frequency f_peak in 5-495 Hz. Reference: specparam
    (formerly FOOOF) SpectralModel, the centre frequency of its strongest
    peak; NaN if it finds no peak or cannot fit. sync_reg returns a bin of the
    PSD (1 Hz apart), specparam the centre of a fitted Gaussian."""
    f, S = welch_input(case)
    sync_reg = peak_frequency(f, S, *F_RANGE)
    ref = np.nan
    try:
        model = SpectralModel(aperiodic_mode='fixed', verbose=False)
        model.fit(f, S, list(F_RANGE))
        peaks = np.atleast_2d(model.results.get_params('periodic'))
        if peaks.size and np.all(np.isfinite(peaks)):
            ref = peaks[np.argmax(peaks[:, 1]), 0]
    except Exception:          # e.g. zero power somewhere: log10(0)
        pass
    return np.array([sync_reg]), np.array([ref])


def spectral_entropy_check(case):
    """Normalized spectral entropy over all frequency bins (0-500 Hz).
    Reference: antropy.spectral_entropy(method='welch', normalize=True),
    on the population rate itself."""
    x, _, _ = signals(case)
    f, S = welch_input(case)
    sync_reg = spectral_entropy(f, S)
    ref = antropy.spectral_entropy(x, sf=1 / BIN_RATE, method='welch',
                                   nperseg=int(round(SEGMENT / BIN_RATE)),
                                   normalize=True)
    return np.array([sync_reg]), np.array([ref])


def elephant_phase(x, sampling=BIN_RATE):
    """Analytic signal of x (a rate sampled every `sampling` seconds) with
    Elephant: sig.butter (4th order, zero-phase sosfiltfilt, as sync_reg) and
    sig.hilbert without padding (as sync_reg; Elephant pads to the next power
    of 2 by default)."""
    signal = neo.AnalogSignal(x[:, None], units='Hz',
                              sampling_period=sampling * pq.s,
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
    + ph.mean_phase_vector, given the spike times as they are.
    spike_triggered_phase takes the sample int((t - t0) / dt), which for a
    spike exactly on a sample time can round down to the previous sample
    (e.g. 0.595 / 0.005 = 118.99...); sync_reg guards against this, so the two
    differ for those spikes."""
    _, _, second_half = signals(case)
    trains = case.trains[:N_SINGLE]
    sync_reg = plv_population(trains, second_half, BIN_RATE, 0.0, T, PLV_BAND)
    hilbert = elephant_phase(second_half)
    phases, _, _ = ph.spike_triggered_phase(
        hilbert, [as_neo(t) for t in trains], interpolate=False)
    ref = [ph.mean_phase_vector(np.asarray(p).ravel())[1] for p in phases]
    return sync_reg, np.array(ref)


def rate_without(case, left_out):
    """Analytic signal (elephant_phase, band 120-160 Hz) of the rate of all
    neurons but those in left_out, in bins of one step DT."""
    others = [t for k, t in enumerate(case.trains) if k not in left_out]
    z = elephant_phase(population_rate(others, DT), DT)
    return np.asarray(z.magnitude).ravel()


def spynal_ppc(z, trains):
    """Spynal's spike_field_ppc of the spikes of the given trains, pooled,
    against the analytic signal z (sampled every DT), passed as spectral
    data. The spikes are a boolean array on the samples of z (the spike
    at step k at sample k), one trial per train so that two spikes at the
    same step are both kept, and are pooled in one window over the whole
    recording. Spikes closer than PPC_EDGE to either end are left out, as
    in sync_reg. Returns (PPC, number of spikes)."""
    n_steps = len(z)
    edge = int(round(PPC_EDGE / DT))
    spikes = np.zeros((1, n_steps, len(trains)), dtype=bool)
    for k, train in enumerate(trains):
        steps = np.round(train / DT).astype(int)
        spikes[0, steps[(steps >= edge) & (steps < n_steps - edge)], k] = True
    analytic = np.repeat(z[None, :, None], len(trains), axis=2)
    value, _, _, n = spike_field_ppc(spikes, analytic, axis=2, time_axis=1,
                                     timepts=np.arange(n_steps) * DT,
                                     timewins=np.array([[0.0, T]]),
                                     data_type='spectral')
    return np.ravel(value)[0], np.ravel(n)[0]


def spike_ppc(case):
    """PPC of each of the first N_SINGLE neurons to the phase of the rate of
    the other N - 1 neurons, in bins of DT, band 120-160 Hz, without the
    spikes closer than PPC_EDGE to either end (ppc_population's defaults).

    sync_reg bins all the spikes once and removes the neuron's own ones from
    the analytic signal through the impulse response of band-pass +
    Hilbert transform (see PPC.py). Reference: for every neuron, the rate
    of the other neurons is built anew and band-passed and
    Hilbert-transformed with Elephant (rate_without), and Spynal's
    spike_field_ppc takes that analytic signal and the neuron's spikes
    (spynal_ppc)."""
    sync_reg = ppc_population(case.trains, DT, 0.0, T, PLV_BAND,
                          edge=PPC_EDGE)[:N_SINGLE]
    ref = [spynal_ppc(rate_without(case, {i}), [case.trains[i]])[0]
           for i in range(N_SINGLE)]
    return sync_reg, np.array(ref)


def pair_ppc(case):
    """Spike-spike PPC_ij of the pairs (0, 1), (2, 3), ..., against the
    rate of the other N - 2 neurons (ppc_pairs's defaults; band,
    bins and PPC_EDGE as in spike_ppc).

    Reference: the analytic signal of the rate of the other neurons with
    Elephant (rate_without), and three spike_field_ppc of Spynal on it: of
    the spikes of i, of j, and of both pooled (spynal_ppc). Spynal has no
    spike-spike PPC, so PPC_ij is obtained from these three by an exact
    conversion. With S = sum_k exp(i theta_k) over M spikes,
    |S|^2 = M (M - 1) PPC + M, and
    |S_i + S_j|^2 = |S_i|^2 + |S_j|^2 + 2 Re(S_i conj(S_j)), so
        PPC_ij = Re(S_i conj(S_j)) / (M_i M_j)
               = [M (M - 1) PPC_ij,pooled - M_i (M_i - 1) PPC_i
                  - M_j (M_j - 1) PPC_j] / (2 M_i M_j),   M = M_i + M_j."""
    pair_list = np.array([(2 * k, 2 * k + 1) for k in range(N_PAIRS)])
    _, sync_reg = ppc_pairs(case.trains, DT, 0.0, T, PLV_BAND, pairs=pair_list,
                        edge=PPC_EDGE)
    ref = []
    for i, j in pair_list:
        z = rate_without(case, {i, j})
        both, M = spynal_ppc(z, [case.trains[i], case.trains[j]])
        p_i, M_i = spynal_ppc(z, [case.trains[i]])
        p_j, M_j = spynal_ppc(z, [case.trains[j]])
        ref.append((M * (M - 1) * both - M_i * (M_i - 1) * p_i
                    - M_j * (M_j - 1) * p_j) / (2 * M_i * M_j))
    return sync_reg, np.array(ref)


def continuous_plv(case):
    """PLV between the rates of the two halves of the population, band
    120-160 Hz, averaged over time, PLV_EDGE left out at each end.
    Reference: Elephant sig.butter + sig.hilbert for the phases, the same
    samples left out, then ph.phase_locking_value, which averages over
    trials: the time samples are passed as the trials."""
    _, first, second_half = signals(case)
    sync_reg = plv_signal_pair(first, second_half, BIN_RATE, PLV_BAND,
                               edge=PLV_EDGE)
    e = int(round(PLV_EDGE / BIN_RATE))
    inner = slice(e, len(first) - e)
    phase_1 = np.angle(elephant_phase(first).magnitude)[inner]
    phase_2 = np.angle(elephant_phase(second_half).magnitude)[inner]
    ref = ph.phase_locking_value(phase_1, phase_2)[0]
    return np.array([sync_reg]), np.array([ref])


def coherence_check(case):
    """Coherence between the rates of the two halves of the population
    (Welch, 1 s segments). Reference: matplotlib.mlab.cohere, written
    independently of SciPy, with the options of mlab_options.

    In the antiphase case the rates have no power between their harmonics,
    so the coherence there is 0/0: round-off leaves a power of 1e-30 or
    less on one side and exactly 0 on the other, which gives 1 on one side
    and NaN on the other. These bins are left out (NaN on both sides)."""
    _, first, second_half = signals(case)
    _, sync_reg = sync_reg_coherence(first, second_half, BIN_RATE, SEGMENT)
    ref, _ = mlab.cohere(first, second_half, **mlab_options(BIN_RATE))
    undefined = np.isnan(sync_reg) | np.isnan(ref)
    sync_reg[undefined] = ref[undefined] = np.nan
    return sync_reg, ref


# =============================================================================
# LFP proxies
# =============================================================================

def lfp_phenomenological(case):
    """L = w_E S_E + w_I S_I, the E and I population spike trains filtered
    by causal exponentials (tau_E = 5 ms, tau_I = 10 ms). Reference:
    Elephant st.instantaneous_rate with an ExponentialKernel and its default
    cutoff, not centred: the proxy is causal by definition, while Elephant
    centres kernels on their median by default. Elephant cuts the kernel
    5 tau after each spike (dropping exp(-5) = 0.7% of its area); sync_reg does
    not cut it."""
    sync_reg, _, _ = phenomenological_lfp(case.trains[:NE], case.trains[NE:],
                                          DT, T, TAU_E, TAU_I, W_E, W_I)
    S_E = elephant_rate(case.trains[:NE],
                        kernels.ExponentialKernel(sigma=TAU_E * pq.s),
                        center=False)
    S_I = elephant_rate(case.trains[NE:],
                        kernels.ExponentialKernel(sigma=TAU_I * pq.s),
                        center=False)
    return sync_reg, W_E * S_E + W_I * S_I


def lfp_network(case):
    """A small network for the synaptic-current proxy: the first LFP_N
    neurons of the case (80% E, 20% I), random synapses with probability
    LFP_P (fixed seed), and only the spikes before LFP_T - delay, so that
    every spike reaches its targets inside the recording. Returns the E
    and I spike trains and the E and I synapses as (pre, post) index
    arrays, the arguments of sync_reg_toolbox.measures.LFP.lfp_proxy."""
    rng = np.random.default_rng(1)
    n_E = 4 * LFP_N // 5
    trains = [t[t < LFP_T - LFP_D] for t in case.trains[:LFP_N]]

    def synapses(n_pre):
        pre, post = np.nonzero(rng.random((n_pre, LFP_N)) < LFP_P)
        return pre, post

    synapses_E = synapses(n_E)
    synapses_I = synapses(LFP_N - n_E)
    return trains[:n_E], trains[n_E:], synapses_E, synapses_I


def lfp_synaptic(case):
    """Synaptic-current proxy |I_E| + |I_I| (w_E = 1, w_I = -1), averaged
    over all E neurons of lfp_network. No reference implementation."""
    trains_E, trains_I, synapses_E, synapses_I = lfp_network(case)
    sync_reg = lfp_proxy(trains_E, trains_I, synapses_E, synapses_I, LFP_J,
                         LFP_G, LFP_D, DT, LFP_T, w_E=1.0, w_I=-1.0,
                         n_sample=None)
    return sync_reg, None


def lfp_rate(case):
    """Whole-network rate smoothed by a Gaussian (sigma = 2 ms). Reference:
    Elephant st.instantaneous_rate (GaussianKernel) with its defaults.
    sync_reg (scipy.ndimage.gaussian_filter1d) cuts the kernel at 4 sigma and
    rescales it to unit sum; Elephant cuts it at 5 sigma and does not
    rescale it. Compared 5 sigma away from the edges: there ndimage
    reflects the signal, while Elephant pads it with zeros."""
    sync_reg = lfp_rate_proxy(case_network_rate(case), DT, H)
    ref = elephant_rate(case.trains, kernels.GaussianKernel(sigma=H * pq.s))
    inside = slice(int(np.ceil(5 * H / DT)), -int(np.ceil(5 * H / DT)))
    return sync_reg[inside], ref[inside]


# =============================================================================
# Aperiodic exponent and spectral prominence
# =============================================================================

def filtered_rate(case):
    """Rate of the whole population filtered by a causal exponential
    (tau = 10 ms) with Elephant, sampled every DT, from t = 0.2 s (after
    the filter onset). Its spectrum is the spectrum of the spikes times the
    Lorentzian 1 / (1 + (2 pi f tau)^2), so that its aperiodic exponent is
    known."""
    kernel = kernels.ExponentialKernel(sigma=TAU_APERIODIC * pq.s)
    rate = elephant_rate(case.trains, kernel, cutoff=30.0, center=False)
    return rate[int(round(T_SKIP / DT)):]


def pyrasa_spectrum(x):
    """PyRASA's IRASA spectrum (Wen and Liu 2016) of a signal sampled every
    DT, over APERIODIC_RANGE: the full Welch PSD and its aperiodic part,
    the median over h = 1.05 ... 1.95 (PyRASA's default) of the geometric
    means of the PSDs of the signal resampled by h and 1/h, which moves the
    peaks away from their frequency but not a power-law background. Welch
    with the toolbox's options: 1 s segments overlapping by half, a
    periodic Hann window (PyRASA's default Hann is symmetric)."""
    return irasa(x, fs=int(round(1 / DT)), band=APERIODIC_RANGE,
                 nperseg=int(round(SEGMENT / DT)),
                 win_func_kwargs={'sym': False})


def aperiodic_check(case):
    """Aperiodic exponent alpha of filtered_rate, fitted over 1-200 Hz by
    specparam in knee mode on its Welch PSD (1 s segments).

    Reference: PyRASA, which separates the peaks by IRASA (pyrasa_spectrum)
    instead of fitting them, and fits the knee model
    log10 S = b - log10(f^chi_1 (k + f^chi_2)) to the aperiodic part
    (chi_1 = 0 is the knee model of specparam); alpha_ref = chi_1 + chi_2,
    the exponent above the knee. IRASA bends a background near its knee:
    on the exact Lorentzian of filtered_rate, this fit gives 1.985 instead
    of 2."""
    x = filtered_rate(case)
    sync_reg = aperiodic_exponent(x, DT, SEGMENT, *APERIODIC_RANGE,
                                  method='specparam')
    fit = pyrasa_spectrum(x).fit_aperiodic_model(fit_func='knee')
    params = fit.aperiodic_params
    ref = params['Exponent_1'].iloc[0] + params['Exponent_2'].iloc[0]
    return np.array([sync_reg]), np.array([ref])


def aperiodic_loglog(case):
    """alpha of filtered_rate by the log-log line (method='loglog') over
    1-200 Hz, knee and peaks included. Reference: NeuroDSP
    aperiodic.fit_irasa, the least-squares line of log10 S against
    log10 f, given the Welch PSD of the signal (scipy.signal.welch, the
    toolbox's options) over the same bins instead of the IRASA background
    it is meant for; alpha_ref = minus its slope."""
    x = filtered_rate(case)
    sync_reg = aperiodic_exponent(x, DT, SEGMENT, *APERIODIC_RANGE,
                                  method='loglog')
    f, S = welch(x, fs=1 / DT, nperseg=int(round(SEGMENT / DT)))
    keep = (f >= APERIODIC_RANGE[0]) & (f <= APERIODIC_RANGE[1])
    _, slope = fit_irasa(f[keep], S[keep])
    return np.array([sync_reg]), np.array([-slope])


def prominence_check(case):
    """Spectral prominence O = P(f_peak) / P_bkg(f_peak) of the dominant
    peak of filtered_rate in 1-200 Hz, on its Welch PSD (1 s segments),
    P_bkg the knee-mode background of specparam.

    Reference: PyRASA, with the IRASA background of pyrasa_spectrum in
    place of P_bkg: f_peak the centre of the highest peak found by its
    get_peaks, without smoothing like the toolbox (a window of one bin and
    polyorder 0), and O_ref the full spectrum over the aperiodic part at
    that bin; NaN if it finds no peak."""
    x = filtered_rate(case)
    f, S = psd(x, DT, SEGMENT)
    _, sync_reg = spectral_prominence(f, S, *APERIODIC_RANGE,
                                      method='specparam')
    spectrum = pyrasa_spectrum(x)
    peaks = spectrum.get_peaks(smoothing_window=1 / SEGMENT, polyorder=0)
    ref = np.nan
    if len(peaks):
        top = peaks.loc[peaks['pw'].idxmax()]
        k = np.argmin(np.abs(spectrum.freqs - top['cf']))
        ref = spectrum.raw_spectrum[0, k] / spectrum.aperiodic[0, k]
    return np.array([sync_reg]), np.array([ref])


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
    """Synaptic events delivered / synaptic events sent to the E neurons:
    sum over time and E neurons of |input| / J, over sum over spikes of the
    number of E targets (times g for I spikes). 1 if every spike reaches
    each E target once."""
    trains_E, trains_I, synapses_E, synapses_I = lfp_network(case)
    n_E = len(trains_E)
    sent = 0.0
    for trains, (pre, post), weight in ((trains_E, synapses_E, 1.0),
                                        (trains_I, synapses_I, LFP_G)):
        out_degree = np.bincount(pre[post < n_E], minlength=len(trains))
        n_spikes = np.array([len(t) for t in trains])
        sent += weight * (out_degree * n_spikes).sum()
    delivered = L.sum() * (DT * 1e3) * n_E / LFP_J
    return delivered / sent


# =============================================================================
# The list of checks: one row of the matrix each
# =============================================================================

@dataclass
class Check:
    key: str                  # short name, used in expected.py and the CSV
    label: str                # row label in the figure
    group: str                # level of description
    compute: Callable         # case -> (sync_reg, reference)
    summary: Callable         # (output, case) -> the number in the matrix
    reference: str            # the reference (st., corr., dis., spec., ph. =
                              # Elephant modules)
    compare_on: tuple = None  # cases where the reference applies (None = all)


CHECKS = [
    # single neuron
    Check('rate', r'Firing rate $\nu$ (Hz)', 'Single neuron', firing_rate,
          mean, 'st.mean_firing_rate'),
    Check('isi_hist', r'ISI histogram (ISI $<$ 25 ms)', 'Single neuron',
          isi_histogram, short_isi_fraction, 'st.isi + np.histogram'),
    Check('cv_isi', r'CV$_\mathrm{ISI}$', 'Single neuron', cv_isi, mean,
          'st.cv(st.isi), ddof=1'),
    Check('cv2', r'CV$_2$', 'Single neuron', cv2, mean, 'st.cv2'),
    Check('lv', r'$L_V$', 'Single neuron', lv, mean, 'st.lv'),
    Check('fano', r'Fano factor $F$ ($w$ = 100 ms)', 'Single neuron',
          fano_factor, mean, r'st.fanofactor $\times\,n/(n-1)$'),
    # pairwise
    Check('ccg', r'CCG ($\tau$ = 0, 1 ms bin)', 'Pairwise',
          cross_correlogram, zero_lag_ccg, 'corr.cross_correlation_histogram'),
    Check('pearson', r'Pearson $\rho$ ($\Delta t$ = 5 ms)', 'Pairwise',
          pearson, mean, 'corr.correlation_coefficient'),
    Check('sttc', r'STTC ($\Delta$ = 5 ms)', 'Pairwise', sttc, mean,
          'corr.spike_time_tiling_coefficient'),
    Check('vp', r'VP ($q$ = 100 s$^{-1}$)', 'Pairwise',
          victor_purpura, per_spike_vp, 'dis.victor_purpura_distance'),
    Check('vr', r'van Rossum ($\tau$ = 10 ms)', 'Pairwise',
          van_rossum, per_spike_vr, r'dis.van_rossum_distance / $\sqrt{2}$'),
    Check('isi_distance', r'ISI-distance $D_I$', 'Pairwise', isi_distance,
          mean, 'PySpike isi_distance'),
    Check('spike_distance', r'SPIKE-distance $D_S$', 'Pairwise',
          spike_distance, mean, 'PySpike spike_distance'),
    # population
    Check('binned_rate', 'Binned rate (1 ms)',
          'Population', binned_rate, binned_fano, 'st.time_histogram'),
    Check('kernel_rate', r'Kernel rate ($h$ = 2 ms)', 'Population',
          kernel_rate, kernel_fano, 'st.instantaneous_rate'),
    Check('chi', r'$\chi$ (spikes, $h$ = 2 ms)', 'Population',
          synchrony_index, single, 'no reference'),
    Check('chi_signals', r'$\chi$ (signals, as $V_m$)', 'Population',
          synchrony_index_signals, single, 'no reference'),
    Check('kuramoto', r'Kuramoto order parameter $R$', 'Population',
          kuramoto_check, mean, 'neurolib kuramoto'),
    Check('autocov', 'Autocovariance (period, ms)', 'Population',
          autocovariance_check, rhythm_period, 'statsmodels acovf'),
    Check('psd_welch', 'PSD Welch (200–400 Hz)', 'Population',
          psd_welch, floor_ratio_welch, 'matplotlib mlab.psd'),
    Check('psd_multitaper', 'PSD multitaper (200–400 Hz)', 'Population',
          psd_multitaper, floor_ratio_multitaper, 'spec.multitaper_psd'),
    # f_peak is compared only where there is a peak to find (the rhythmic
    # case). specparam cannot fit the antiphase spectrum: its power is
    # exactly 0 between the harmonics, and specparam works on log10(power).
    Check('f_peak', r'$f_\mathrm{peak}$ (Hz)', 'Population',
          peak_frequency_check, single, 'specparam SpectralModel',
          compare_on=('rhythmic',)),
    Check('spectral_entropy', r'Spectral entropy $H_S$ (0–500 Hz)',
          'Population', spectral_entropy_check, single,
          'antropy.spectral_entropy'),
    Check('spike_plv', r'Spike–population PLV', 'Population', spike_plv,
          mean, 'ph.spike_triggered_phase'),
    Check('ppc', r'Spike–population PPC', 'Population', spike_ppc, mean,
          'Spynal spike_field_ppc'),
    Check('ppc_pairs', r'Spike–spike PPC$_{ij}$', 'Population', pair_ppc,
          mean, 'Spynal spike_field_ppc (i, j, both)'),
    # continuous signals
    Check('lfp_phenomenological', 'LFP proxy (filtered spikes)',
          'Continuous signals', lfp_phenomenological, lfp_variance,
          'st.instantaneous_rate (exp. kernel)'),
    Check('lfp_synaptic', 'LFP proxy (synaptic currents)',
          'Continuous signals', lfp_synaptic, delivered_fraction,
          'no reference'),
    Check('lfp_rate', 'LFP proxy (smoothed rate)',
          'Continuous signals', lfp_rate, smoothed_fano,
          'st.instantaneous_rate'),
    Check('coherence', 'Coherence (halves, 140 Hz)', 'Continuous signals',
          coherence_check, coherence_at_f0, 'matplotlib mlab.cohere'),
    Check('continuous_plv', 'Continuous PLV (halves)', 'Continuous signals',
          continuous_plv, single, 'ph.phase_locking_value'),
    # The knee exponent is compared where the background is the knee of the
    # filter (cases A, B, E); in the jittered case it falls as a Gaussian
    # and in the antiphase case there are only lines, so the two ways of
    # separating the peaks need not agree. O is compared only where there
    # is a peak (the rhythmic case).
    Check('aperiodic', r'Aperiodic exponent $\alpha$ (specparam)',
          'Continuous signals', aperiodic_check, single,
          r'PyRASA knee, $\chi_1 + \chi_2$',
          compare_on=('poisson', 'identical', 'rhythmic')),
    Check('aperiodic_loglog', r'Aperiodic exponent $\alpha$ (log-log)',
          'Continuous signals', aperiodic_loglog, single,
          'NeuroDSP fit_irasa'),
    Check('prominence', r'Spectral prominence $O$', 'Continuous signals',
          prominence_check, single, 'PyRASA (IRASA background)',
          compare_on=('rhythmic',)),
]
