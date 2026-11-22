"""
Evidence for every difference between our measures and the references
reported by run_validation.py (and for the conventions matched in
comparisons.py). Each section isolates one cause and shows that, once it is
taken into account, the two codes agree to rounding error. Nothing in
measures/ is changed: where a cause is in our code, the corrected rule is
written out here, in this script only.

Run from the repository root (about 20 s):
    python validation/diagnose_differences.py
"""

import os
import sys

import numpy as np
import quantities as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import comparisons as C
from cases import DT, T, make_cases
from elephant import conversion as conv
from elephant import phase_analysis as ph
from elephant import spectral as spec
from elephant import spike_train_correlation as corr
from elephant import spike_train_dissimilarity as dis
from elephant import statistics as st
from measures.pearson import binned_counts, pearson_pair
from measures.PSD import multitaper_psd
from measures.STTC import sttc_pair, tiling_fraction
from measures.van_rossum import van_rossum_pair
from scipy.signal.windows import dpss
from scipy.stats import norm

CASES = {case.key: case for case in make_cases()}


def section(title):
    print('\n' + title + '\n' + '-' * len(title))


# --- 1. Pearson: spikes on a bin edge ------------------------------------------
section('1. Pearson rho: spikes exactly on a bin edge (measures/pearson.py)')
print("binned_counts takes floor((t - t_start) / bin) without the rounding\n"
      "guard of pop_rate.py: for t = 0.595 s, 0.595 / 0.005 = 118.99999999999999,\n"
      "so the spike goes to bin 118 instead of 119. Elephant puts it in 119.")
n_bins = int(round(T / C.BIN_PEARSON))
for key in ('poisson', 'sync_regular'):
    t = np.concatenate(CASES[key].trains[:2 * C.N_PAIRS])
    k = np.round(t / C.BIN_PEARSON)
    on_edge = np.isclose(t, k * C.BIN_PEARSON, atol=DT / 10, rtol=0)
    early = on_edge & (np.floor(t / C.BIN_PEARSON) == k - 1)
    worst = 0.0
    for a, b in C.pairs(CASES[key]):          # spikes moved off the edges
        a, b = a + DT / 4, b + DT / 4
        ours = pearson_pair(binned_counts(a, C.BIN_PEARSON, 0, n_bins),
                            binned_counts(b, C.BIN_PEARSON, 0, n_bins))
        ref = corr.correlation_coefficient(conv.BinnedSpikeTrain(
            [C.as_neo(a), C.as_neo(b)], bin_size=C.BIN_PEARSON * pq.s,
            t_start=0 * pq.s, t_stop=T * pq.s))[0, 1]
        worst = max(worst, abs(ours - ref))
    print(f"  {key:13s}: {on_edge.sum()} spikes on an edge, {early.sum()} put in "
          f"the previous bin; with spikes off the edges, max |ours - Elephant| = "
          f"{worst:.0e}")

# --- 2. STTC: two conventions ------------------------------------------------
section('2. STTC: "within Delta" (measures/STTC.py and Elephant)')
print("Ours counts a coincidence when |t_a - t_b| < Delta; Elephant when\n"
      "<= Delta. Elephant also tests it with np.isclose(t_a, t_b,\n"
      "atol=Delta), whose default rtol=1e-5 widens the window to Delta + 1e-5 t_b:\n"
      f"at t = {T:.0f} s the 5 ms window is {(C.DELTA_STTC + 1e-5 * T) * 1e3:.1f} ms.")


def sttc_elephant_rule(a, b, delta):
    """Our STTC with Elephant's coincidence rule (this script only)."""
    def P(x, y):
        return np.mean([np.any(np.abs(y - s) <= delta + 1e-5 * np.abs(y))
                        for s in x])
    PA, PB = P(a, b), P(b, a)
    TA, TB = tiling_fraction(a, delta, 0, T), tiling_fraction(b, delta, 0, T)
    return 0.5 * ((PA - TB) / (1 - PA * TB) + (PB - TA) / (1 - PB * TA))


for key in ('poisson', 'jittered', 'async_regular'):
    exact = 0
    worst_ours, worst_rule = 0.0, 0.0
    for a, b in C.pairs(CASES[key]):
        exact += np.sum(np.isclose(np.abs(np.subtract.outer(a, b)),
                                   C.DELTA_STTC, atol=DT / 10, rtol=0))
        ref = corr.spike_time_tiling_coefficient(C.as_neo(a), C.as_neo(b),
                                                 dt=C.DELTA_STTC * pq.s)
        worst_ours = max(worst_ours, abs(sttc_pair(a, b, C.DELTA_STTC, 0, T)
                                         - ref))
        worst_rule = max(worst_rule, abs(sttc_elephant_rule(a, b, C.DELTA_STTC)
                                         - ref))
    print(f"  {key:13s}: {exact} spike pairs exactly 5 ms apart; max |ours - "
          f"Elephant| = {worst_ours:.1e}, with Elephant's rule = {worst_rule:.0e}")

# --- 3. Spike PLV: Elephant's sample at a spike --------------------------------
section('3. Spike PLV: sample taken at a spike (Elephant)')
print("ph.spike_triggered_phase takes the sample int((t - t0) / dt): a spike\n"
      "exactly on a sample time can fall in the previous sample. comparisons.py\n"
      "therefore gives Elephant the spike times moved by DT/4.")
case = CASES['poisson']
_, _, other_half = C.signals(case)
hilbert = C.elephant_phase(other_half)
trains = case.trains[:C.N_SINGLE]
t = np.concatenate(trains)
moved = np.sum(((t - 0) / C.BIN_RATE).astype(int)
               != np.floor(np.round(t / C.BIN_RATE, 6)).astype(int))
for shift in (0.0, DT / 4):
    phases, _, _ = ph.spike_triggered_phase(
        hilbert, [C.as_neo(x, shift=shift) for x in trains], interpolate=False)
    ref = np.array([ph.mean_phase_vector(np.asarray(p).ravel())[1]
                    for p in phases])
    ours, _ = C.spike_plv(case)
    print(f"  spikes moved by {shift * 1e3:.3f} ms: max |ours - Elephant| = "
          f"{np.max(np.abs(ours - ref)):.0e}")
print(f"  ({moved} of {t.size} spikes get the previous sample from Elephant "
      "without the shift)")

# --- 4. Multitaper PSD ---------------------------------------------------------
section('4. Multitaper PSD: three conventions of Elephant')
x, _, _ = C.signals(CASES['rhythmic'])
nw = T * C.MT_W
K = int(np.floor(2 * nw)) - 1
_, ours = multitaper_psd(x, C.BIN_RATE, C.MT_W)
_, raw = spec.multitaper_psd(x, fs=1 / C.BIN_RATE, nw=nw, num_tapers=K)
raw = np.asarray(raw).ravel()
print(f"  mean not removed: DC bin {raw[0]:.3g} (ours {ours[0]:.3g})")
_, el = spec.multitaper_psd(x - x.mean(), fs=1 / C.BIN_RATE, nw=nw,
                            num_tapers=K)
el = np.asarray(el).ravel()
print(f"  Nyquist bin doubled: Elephant / ours = {el[-1] / ours[-1]:.3f}")
print(f"  periodic tapers (dpss(sym=False)): max relative difference "
      f"{np.max(np.abs(el[:-1] - ours[:-1])) / ours.max():.1e}")
tapers = dpss(len(x), nw, Kmax=K, sym=True)
same = np.mean(np.abs(np.fft.rfft((x - x.mean()) * tapers)) ** 2, axis=0)
same[1:] *= 2
same *= C.BIN_RATE
print(f"  Elephant's formula with symmetric tapers: max relative difference "
      f"{np.max(np.abs(same[:-1] - ours[:-1])) / ours.max():.0e}")

# --- 5. Conversions and settings used in comparisons.py ------------------------
section('5. Conventions matched in comparisons.py')
one = np.array([1.0])
print(f"  van Rossum, one spike vs none: ours {van_rossum_pair(one, [], 0.01, np.inf):.4f}"
      f" (van Rossum 2001), Elephant "
      f"{dis.van_rossum_distance([C.as_neo(one), C.as_neo(np.array([]))], time_constant=10 * pq.ms)[0, 1]:.4f}"
      " -> Elephant / sqrt(2)")
isi = np.diff(CASES['poisson'].trains[0])
print(f"  CV: Elephant default {st.cv(isi):.6f} (ddof=0), with ddof=1 "
      f"{st.cv(isi, ddof=1):.6f}; ratio sqrt(n/(n-1)) = "
      f"{np.sqrt(isi.size / (isi.size - 1)):.6f}")
ours, ref = C.lfp_rate(CASES['poisson'])
ratio = ours / ref
print(f"  Smoothed-rate LFP proxy: ours / Elephant = {ratio.mean():.7f}, the "
      f"same at every sample (s.d. {ratio.std():.0e}): a kernel normalization.\n"
      f"  scipy.ndimage rescales the Gaussian cut at 4 sigma to unit sum, "
      f"Elephant does not (it misses ~2 Phi(-4) = {2 * norm.cdf(-4):.1e} of the "
      f"area)")
print(f"  Exponential kernel: Elephant's default cutoff 5 tau drops "
      f"exp(-5) = {np.exp(-5):.4f} of its area: cutoff=30 is used")

# --- 6. f_peak on the antiphase case -------------------------------------------
section('6. f_peak, antiphase case: harmonics of equal power')
f, S = C.welch_input(CASES['antiphase'])
harmonics = np.arange(40, 500, 40)
print("  Welch PSD at the harmonics of 40 Hz:",
      ', '.join(f'{S[h]:.6g}' for h in harmonics[:4]), '...')
print(f"  relative spread over all {harmonics.size} harmonics: "
      f"{np.ptp(S[harmonics]) / S[harmonics].mean():.0e}: f_peak can be any")
