"""
Analytical expectations: what each measure should give on each case.

Every value is derived from how the case was built (cases.py), never from
running a measure, and comes with a tolerance fixed in advance:

- exact(v): identities that hold for any realization (e.g. identical
  trains have distance 0), up to floating-point error;
- statistical(v, sd, n): a value that holds on average, with tolerance
  Z = 4 standard errors, sd being the standard deviation for one neuron or
  pair (or a bound on it) and n the number of independent neurons or pairs
  averaged; with ~150 statistical cells, the chance that any of them fails
  by bad luck is about 1%;
- Expect(v, tol): a tolerance justified in the comment next to it.

Spike times are rounded to the grid DT, which adds a uniform error of
variance DT^2 / 12 to every jittered spike: jitter values below include it
(sigma_eff). A missing entry means no closed form: the cell is shown grey.

Notation: Phi = standard normal CDF, sinc(x) = sin(pi x) / (pi x).
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfreqz
from scipy.special import erfc
from scipy.stats import norm

from cases import (DEPTH, DT, F0, JITTER_COPIES, JITTER_PERIODIC, N, NU,
                   PERIOD, T)
from comparisons import (BIN_PEARSON, BIN_RATE, CCG_WINDOW, DELTA_STTC, H,
                         LFP_N, N_PAIRS, N_SINGLE, NE, PLV_BAND, Q_VP,
                         SEGMENT, TAU_E, TAU_I, TAU_VR, W_E, W_I)

Z = 4.0
N_ISI = NU * T - 1                  # ISIs of one Poisson train (~399)


@dataclass
class Expect:
    value: float
    tol: float
    harmonic: bool = False    # True: any multiple k * value (k >= 1) agrees


def exact(value, tol=1e-9):
    return Expect(value, tol)


def statistical(value, sd, n=1):
    return Expect(value, Z * sd / np.sqrt(n))


def relative(value, rel):
    return Expect(value, rel * abs(value))


def sigma_eff(sigma):
    """Jitter s.d. including the rounding to the DT grid."""
    return np.sqrt(sigma ** 2 + DT ** 2 / 12)


def sinc(x):
    return np.sinc(x)               # numpy's sinc is sin(pi x) / (pi x)


SIGMA_C = sigma_eff(JITTER_COPIES)      # copies (case C)
SIGMA_P = sigma_eff(JITTER_PERIODIC)    # periodic cases (F, G)


def rates_G(case, n=None):
    return case.known['rates'][:n]


# --- helpers shared by several measures ---------------------------------

def same_bin_correlation(width, s):
    """Correlation of the counts in bins of the given width of two copies
    of a Poisson train whose spikes differ by U ~ N(0, s^2):
    E[(width - |U|)+] / width (the two copies of a spike share a bin with
    probability (width - |U|)+ / width)."""
    phi = lambda u: np.exp(-u ** 2 / (2 * s ** 2)) / (s * np.sqrt(2 * np.pi))
    first = width * (norm.cdf(width / s) - 0.5)
    second = s ** 2 * (phi(0) - phi(width))
    return 2 * (first - second) / width


def periodic_bin_probabilities(width, sigma, offset=PERIOD / 4):
    """For the in-phase periodic case: probability q_j that a neuron's
    spike of one period falls in bin j of width `width` (bins tile the
    period from its start). The spike is at offset + jitter, rounded to the
    DT grid, so bin j catches offset + jitter in [j w - DT/2, (j+1) w - DT/2)."""
    edges = np.arange(int(round(PERIOD / width)) + 1) * width - DT / 2
    return np.diff(norm.cdf((edges - offset) / sigma))


def filter_gain():
    """|H(f)|^4 of the band-pass of PLV.instantaneous_phase (4th-order
    Butterworth applied forward and backward), on a fine frequency grid."""
    fs = 1 / BIN_RATE
    sos = butter(4, [PLV_BAND[0] / (fs / 2), PLV_BAND[1] / (fs / 2)],
                 btype='band', output='sos')
    f, h = sosfreqz(sos, worN=20000, fs=fs)
    return f, np.abs(h) ** 4


def phase_noise(n_neurons):
    """Variance of the phase error of the band-passed rate of n_neurons
    Poisson neurons sharing the 140 Hz rhythm: noise / (2 signal), with the
    one-sided shot-noise density 2 nu / n_neurons integrated over the
    filter, and the rhythm of variance (nu m sinc(f0 dt))^2 / 2."""
    f, gain = filter_gain()
    noise = 2 * NU / n_neurons * np.trapezoid(gain, f)
    signal = (NU * DEPTH * sinc(F0 * BIN_RATE)) ** 2 / 2 * np.interp(F0, f, gain)
    return noise / (2 * signal)


def welch_segments():
    """Number K of 50%-overlapping Welch segments, and the effective
    number K / (1 + 2 c^2) with c = 1/6 the overlap correlation of a Hann
    window (Welch 1967): the coherence of unrelated signals is ~1 / K_eff."""
    n, n_seg = int(round(T / BIN_RATE)), int(round(SEGMENT / BIN_RATE))
    K = (n - n_seg) // (n_seg // 2) + 1
    return K, K / (1 + 2 * (1 / 6) ** 2)


def exp_lag_average(s, tau):
    """E[exp(-|U| / tau)] for U ~ N(0, s^2)."""
    return np.exp(s ** 2 / (2 * tau ** 2)) * erfc(s / (np.sqrt(2) * tau))


# =============================================================================
# Single-neuron measures (mean over the first N_SINGLE neurons)
# =============================================================================

def rate(case):
    k = case.known
    return {
        'poisson': statistical(NU, np.sqrt(NU / T), N_SINGLE),
        'identical': exact(k.get('n_master', 0) / T),
        # a jittered copy can lose a spike at the edges or merge two on the
        # grid: allow 2 spikes per train
        'jittered': Expect(k.get('n_master', 0) / T, 2 / T),
        'antiphase': exact(NU),
        'rhythmic': statistical(NU, np.sqrt(NU / T), N_SINGLE),
        'sync_regular': exact(NU),
        # random phase: E[count] = nu_i T exactly, with at most one spike
        # more or less per train (s.d. <= 1/2)
        'async_regular': statistical(np.mean(k['rates'][:N_SINGLE])
                                     if 'rates' in k else 0, 0.5 / T,
                                     N_SINGLE),
    }


def isi_hist(case):
    p = 1 - np.exp(-0.5)            # Poisson: P(ISI < 1 / (2 nu))
    sd = np.sqrt(p * (1 - p))       # per ISI (Bernoulli)
    return {
        'poisson': statistical(p, sd, N_SINGLE * N_ISI),
        'identical': statistical(p, sd, N_ISI),
        'jittered': statistical(p, sd, N_ISI),
        'antiphase': exact(0.0),
        'sync_regular': exact(0.0),         # ISIs 50 ms +- 1.4 ms
        'async_regular': exact(0.0),        # ISIs >= 40 ms
    }


def cv_isi(case):
    # Poisson: exponential ISIs, CV = 1, s.d. of the estimate 1/sqrt(n)
    # (delta method). Jittered periodic: ISI = P + e2 - e1, s.d.
    # sqrt(2) sigma, so CV = sqrt(2) sigma / P; relative s.d. of the
    # estimate <= sqrt(2 / n).
    sr = np.sqrt(2) * SIGMA_P / PERIOD
    ar = np.sqrt(2) * SIGMA_P * np.mean(rates_G(case, N_SINGLE)) \
        if case.key == 'async_regular' else 0
    return {
        'poisson': statistical(1.0, 1 / np.sqrt(N_ISI), N_SINGLE),
        'identical': statistical(1.0, 1 / np.sqrt(N_ISI)),
        'jittered': statistical(1.0, 1 / np.sqrt(N_ISI)),
        'antiphase': exact(0.0),
        'sync_regular': statistical(sr, sr * np.sqrt(2 / N_ISI), N_SINGLE),
        'async_regular': statistical(ar, ar * np.sqrt(2 / N_ISI), N_SINGLE),
    }


def cv2(case):
    # Poisson: for two independent exponential ISIs, x = (I1 - I2)/(I1 + I2)
    # is uniform on (-1, 1), so each term 2|x| has mean 1 and variance 1/3;
    # adjacent terms share an ISI, so the variance of the mean is at most
    # 3x that of independent terms: s.d. <= sqrt(1/n).
    # Jittered periodic: I2 - I1 = e3 - 2 e2 + e1 ~ N(0, 6 sigma^2) and
    # I1 + I2 ~ 2P, so CV2 = E|N(0, 6 sigma^2)| / P = sqrt(12/pi) sigma / P;
    # one term has s.d. sqrt(6 (1 - 2/pi)) sigma / P (x sqrt(3), as above).
    per_term = np.sqrt(6 * (1 - 2 / np.pi)) * SIGMA_P * np.sqrt(3 / N_ISI)
    sr = np.sqrt(12 / np.pi) * SIGMA_P / PERIOD
    ar = np.sqrt(12 / np.pi) * SIGMA_P * np.mean(rates_G(case, N_SINGLE)) \
        if case.key == 'async_regular' else 0
    return {
        'poisson': statistical(1.0, np.sqrt(1 / N_ISI), N_SINGLE),
        'identical': statistical(1.0, np.sqrt(1 / N_ISI)),
        'jittered': statistical(1.0, np.sqrt(1 / N_ISI)),
        'antiphase': exact(0.0),
        'sync_regular': statistical(sr, per_term / PERIOD, N_SINGLE),
        'async_regular': statistical(ar, per_term * NU, N_SINGLE),
    }


def lv(case):
    # Poisson: 3 x^2 with x uniform on (-1, 1): mean 1, variance 4/5,
    # s.d. of the mean <= sqrt(3 * 0.8 / n). Jittered periodic:
    # x ~ N(0, 6 sigma^2 / (2P)^2), so L_V = 3 E[x^2] = 4.5 sigma^2 / P^2;
    # one term is chi-square with 1 d.o.f. (relative s.d. sqrt(2)).
    rel = np.sqrt(2) * np.sqrt(3 / N_ISI)
    sr = 4.5 * SIGMA_P ** 2 / PERIOD ** 2
    ar = 4.5 * SIGMA_P ** 2 * np.mean(rates_G(case, N_SINGLE) ** 2) \
        if case.key == 'async_regular' else 0
    return {
        'poisson': statistical(1.0, np.sqrt(2.4 / N_ISI), N_SINGLE),
        'identical': statistical(1.0, np.sqrt(2.4 / N_ISI)),
        'jittered': statistical(1.0, np.sqrt(2.4 / N_ISI)),
        'antiphase': exact(0.0),
        'sync_regular': statistical(sr, sr * rel, N_SINGLE),
        'async_regular': statistical(ar, ar * rel, N_SINGLE),
    }


# =============================================================================
# Pairwise measures (mean over N_PAIRS pairs). Pairs of the async_regular
# case have no entry: two periodic neurons with close rates stay in step for
# much of the 20 s, so a pair of independent neurons can be strongly
# correlated over the recording, and no simple standard error applies.
# =============================================================================

def ccg(case):
    """Normalized correlogram in the 1 ms bin at zero lag (W = 1 ms)."""
    W = CCG_WINDOW
    chance_sd = 1 / np.sqrt(NU ** 2 * T * W)     # Poisson count of chance pairs
    out = {'poisson': statistical(1.0, chance_sd, N_PAIRS),
           'antiphase': exact(0.0)}
    # rhythm: R / nu^2 = 1 + (m^2 / 2) cos(2 pi f0 tau), averaged over the
    # 10 lags of the bin
    lags = np.arange(-5, 5) * DT
    rhythm = 1 + DEPTH ** 2 / 2 * np.mean(np.cos(2 * np.pi * F0 * lags))
    out['rhythmic'] = statistical(rhythm, chance_sd, N_PAIRS)
    if 'n_master' in case.known:
        n = case.known['n_master']
        if case.key == 'identical':
            # n self-pairs at lag 0, plus chance pairs in the 9 other lags
            # (no two spikes of a train share a step)
            chance = n * (n / T) * 9 * DT
            value = (n + chance) / (T * W * (n / T) ** 2)
            out['identical'] = statistical(value, np.sqrt(chance)
                                           / (T * W * (n / T) ** 2))
        else:
            # the two copies of a spike differ by U ~ N(0, 2 sigma^2): a
            # fraction q falls in the bin; plus chance pairs at rate nu^2
            s = np.sqrt(2) * SIGMA_C
            q = norm.cdf((W / 2 - DT / 2) / s) - norm.cdf((-W / 2 - DT / 2) / s)
            value = q * T / (n * W) + 1
            sd = np.sqrt(n * q * (1 - q) + n * (n / T) * W) / (T * W * (n / T) ** 2)
            out['jittered'] = statistical(value, sd)
    # in phase: only the partner spike of the same period can fall in the
    # bin (other spikes are >= 45 ms away)
    s = np.sqrt(2) * SIGMA_P
    q = norm.cdf((W / 2 - DT / 2) / s) - norm.cdf((-W / 2 - DT / 2) / s)
    n = NU * T
    out['sync_regular'] = statistical(q * T / (n * W),
                                      np.sqrt(n * q * (1 - q)) / (T * W * NU ** 2),
                                      N_PAIRS)
    return out


def pearson(case):
    n_bins = T / BIN_PEARSON
    p = NU * BIN_PEARSON                        # mean count per bin
    out = {
        'poisson': statistical(0.0, 1 / np.sqrt(n_bins), N_PAIRS),
        'identical': exact(1.0),
        # antiphase: never in the same bin, so Cov = -p^2, Var = p(1 - p)
        'antiphase': exact(-p / (1 - p)),
    }
    rho = same_bin_correlation(BIN_PEARSON, np.sqrt(2) * SIGMA_C)
    out['jittered'] = statistical(rho, (1 - rho ** 2) / np.sqrt(n_bins))
    # rhythm: the mean count of a bin varies with its phase, with variance
    # V = (nu m sin(pi f0 dt) / (pi f0))^2 / 2; rho = V / (nu dt + V)
    V = (NU * DEPTH * np.sin(np.pi * F0 * BIN_PEARSON) / (np.pi * F0)) ** 2 / 2
    out['rhythmic'] = statistical(V / (p + V), 1 / np.sqrt(n_bins), N_PAIRS)
    # in phase: counts are 0 or 1; a spike lands in bin j of its period
    # with probability q_j, independently for the two neurons
    q = periodic_bin_probabilities(BIN_PEARSON, JITTER_PERIODIC)
    both = np.sum(q ** 2) / len(q)              # E[n_a n_b] per bin
    rho = (both - p ** 2) / (p - p ** 2)
    sd = np.sqrt(NU * T * np.sum(q ** 2) * (1 - np.sum(q ** 2))) / n_bins \
        / (p - p ** 2)
    out['sync_regular'] = statistical(rho, sd, N_PAIRS)
    return out


def sttc(case):
    D = DELTA_STTC
    tiling = 1 - np.exp(-2 * D * NU)            # Poisson: P(a spike within D)
    chance_sd = np.sqrt(tiling * (1 - tiling) / (NU * T)) / (1 - tiling)
    out = {
        'poisson': statistical(0.0, chance_sd, N_PAIRS),
        'identical': exact(1.0),
        # antiphase: no spike of B within 5 ms of A (P_A = 0); the tiles of
        # B cover 2 D / P of the time
        'antiphase': exact(-2 * D / PERIOD),
    }
    # rhythm: with Lambda(t) the expected number of B spikes in [t-D, t+D],
    # T_B = <1 - exp(-Lambda)>_t and P_A = <rate (1 - exp(-Lambda))>_t / nu
    t = np.linspace(0, 1 / F0, 2001)[:-1]
    rate = NU * (1 + DEPTH * np.cos(2 * np.pi * F0 * t))
    Lam = 2 * D * NU + NU * DEPTH / (np.pi * F0) * np.sin(2 * np.pi * F0 * D) \
        * np.cos(2 * np.pi * F0 * t)
    T_B = np.mean(1 - np.exp(-Lam))
    P_A = np.mean(rate * (1 - np.exp(-Lam))) / NU
    out['rhythmic'] = statistical((P_A - T_B) / (1 - P_A * T_B), chance_sd,
                                  N_PAIRS)
    # in phase: the partner spike is within D with probability q; tiles of
    # 2D every P do not overlap
    q = 2 * norm.cdf(D / (np.sqrt(2) * SIGMA_P)) - 1
    T_B = 2 * D / PERIOD
    out['sync_regular'] = statistical((q - T_B) / (1 - q * T_B),
                                      np.sqrt(q * (1 - q) / (NU * T)) / (1 - T_B),
                                      N_PAIRS)
    return out


def vp(case):
    # in phase: every spike is matched to its partner by a shift (|U| < 20
    # ms always), costing q |U|, U ~ N(0, 2 sigma^2): d / (2n) = q E|U| / 2
    s = np.sqrt(2) * SIGMA_P
    value = Q_VP * s * np.sqrt(2 / np.pi) / 2
    sd = Q_VP * s * np.sqrt(1 - 2 / np.pi) / 2 / np.sqrt(NU * T)
    return {
        'identical': exact(0.0),
        # antiphase: a 25 ms shift costs 2.5 > 2, so every spike is deleted
        # and re-inserted: d = n_A + n_B
        'antiphase': exact(1.0),
        'sync_regular': statistical(value, sd, N_PAIRS),
    }


def vr(case):
    # Independent equal-rate trains: E[d^2] = (n_A + n_B) / 2 (chance terms
    # cancel), so d / sqrt(n) = 1; s.d. per pair bounded by 0.05.
    # Copies differing by U: d^2 / n = 1 - E[exp(-|U| / tau)].
    # Antiphase periodic: d^2 / n = coth(a/2) - 1/sinh(a/2) = tanh(a/4),
    # a = P / tau (sums of exp(-|k| a) and exp(-|k + 1/2| a)); edge terms
    # are O(1/n).
    out = {
        'poisson': statistical(1.0, 0.05, N_PAIRS),
        'identical': exact(0.0),
        'antiphase': Expect(np.sqrt(np.tanh(PERIOD / (4 * TAU_VR))), 1e-3),
        'rhythmic': statistical(1.0, 0.05, N_PAIRS),
    }
    s = np.sqrt(2) * SIGMA_C
    out['jittered'] = statistical(np.sqrt(1 - exp_lag_average(s, TAU_VR)), 0.01)
    s = np.sqrt(2) * SIGMA_P
    mean_e = exp_lag_average(s, TAU_VR)
    sd_e = np.sqrt(exp_lag_average(s, TAU_VR / 2) - mean_e ** 2)
    value = np.sqrt(1 - mean_e)
    out['sync_regular'] = statistical(value, sd_e / np.sqrt(NU * T)
                                      / (2 * value), N_PAIRS)
    return out


def isi_distance(case):
    # Poisson: the ISI containing t is length-biased, Gamma(2, nu); for two
    # independent ones X/(X+Y) ~ Beta(2, 2) and E[1 - min/max] = 1/2.
    # s.d. per pair bounded by 0.03.
    return {'poisson': statistical(0.5, 0.03, N_PAIRS),
            'identical': exact(0.0),
            # identical intervals everywhere, edges included (auxiliary
            # spikes make the edge intervals equal to the period)
            'antiphase': exact(0.0)}


def spike_distance(case):
    # antiphase: S(t) = shift / period inside; edge intervals differ: O(1/n)
    return {'identical': exact(0.0),
            'antiphase': Expect(0.5, 0.005)}


# =============================================================================
# Population measures
# =============================================================================

def binned_rate(case):
    """Population Fano factor F = Var(C) / E[C] of the counts C per 1 ms
    bin. Tolerance: the dispersion index of n bins has relative s.d.
    sqrt(2 / n)."""
    w = BIN_RATE
    rel = Z * np.sqrt(2 / (T / w))
    out = {'poisson': relative(1.0, rel),
           # identical: C = N c with c Poisson, so F = N
           'identical': relative(N, rel),
           # antiphase: N/2 spikes in 2 bins of every 50: F = N (1/2 - nu w)
           'antiphase': exact(N * (0.5 - NU * w), 1e-6),
           # rhythm: F = 1 + N w Var_t(rate) / nu, the bin-averaged rhythm
           # having amplitude nu m sinc(f0 w)
           'rhythmic': relative(1 + N * w * (NU * DEPTH * sinc(F0 * w)) ** 2
                                / 2 / NU, rel)}
    # jittered: two copies share a bin with correlation rho(w)
    rho = same_bin_correlation(w, np.sqrt(2) * SIGMA_C)
    out['jittered'] = relative(1 + (N - 1) * rho, rel)
    # in phase: C_j ~ Binomial(N, q_j) in bin j of each period
    q = periodic_bin_probabilities(w, JITTER_PERIODIC)
    mean_C = N * q.mean()
    var_C = np.mean(N * q * (1 - q) + (N * q) ** 2) - mean_C ** 2
    out['sync_regular'] = relative(var_C / mean_C, rel)
    # random phases: each neuron has 0 or 1 spike per bin (p_i = nu_i w),
    # independently: F = 1 - w sum nu_i^2 / sum nu_i
    if case.key == 'async_regular':
        r = rates_G(case)
        out['async_regular'] = relative(1 - w * np.sum(r ** 2) / np.sum(r), rel)
    return out


def kernel_rate(case):
    """Var(r_h) in units of the Poisson value nu int K^2 / N, with
    int K^2 = 1/(2 sqrt(pi) h) =: I2. Two copies of a spike shifted by U
    overlap by (K*K)(U) = N(U; 0, 2h^2): for U ~ N(0, 2 sigma^2) their
    correlation is c = 1 / sqrt(1 + sigma^2 / h^2). Tolerance: the
    variance of ~T / (2 sqrt(pi) h) independent samples has relative s.d.
    sqrt(2 / n)."""
    I2 = 1 / (2 * np.sqrt(np.pi) * H)
    rel = Z * np.sqrt(2 * 2 * np.sqrt(np.pi) * H / T)
    c_copies = 1 / np.sqrt(1 + SIGMA_C ** 2 / H ** 2)
    var_periodic = NU * I2 - NU ** 2          # one periodic neuron
    cov_sr = NU / (2 * np.sqrt(np.pi) * np.sqrt(H ** 2 + SIGMA_P ** 2)) - NU ** 2
    rhythm = (NU * DEPTH) ** 2 / 2 * np.exp(-(2 * np.pi * F0 * H) ** 2)
    out = {
        'poisson': relative(1.0, rel),
        'identical': relative(N, rel),
        'jittered': relative(1 + (N - 1) * c_copies, rel),
        # antiphase: r_h = (u_A + u_B) / 2, cov(u_A, u_B) = -nu^2
        'antiphase': relative((var_periodic - NU ** 2) / 2 * N / (NU * I2),
                              0.01),
        'rhythmic': relative(1 + N * rhythm / (NU * I2), rel),
        'sync_regular': relative((var_periodic + (N - 1) * cov_sr)
                                 / (NU * I2), rel),
    }
    if case.key == 'async_regular':
        r = rates_G(case)
        out['async_regular'] = relative(1 - np.sum(r ** 2) / (np.sum(r) * I2),
                                        rel)
    return out


def chi(case):
    """chi^2 = 1/N + (1 - 1/N) c, c the correlation of two filtered
    neurons (same kernel algebra as kernel_rate)."""
    I2 = 1 / (2 * np.sqrt(np.pi) * H)
    from_c = lambda c: np.sqrt(1 / N + (1 - 1 / N) * c)
    var_periodic = NU * I2 - NU ** 2
    cov_sr = NU / (2 * np.sqrt(np.pi) * np.sqrt(H ** 2 + SIGMA_P ** 2)) - NU ** 2
    rhythm = (NU * DEPTH) ** 2 / 2 * np.exp(-(2 * np.pi * F0 * H) ** 2)
    return {
        'poisson': relative(1 / np.sqrt(N), 0.05),
        'identical': exact(1.0),
        'jittered': relative(from_c(1 / np.sqrt(1 + SIGMA_C ** 2 / H ** 2)),
                             0.03),
        # two clusters of identical neurons: chi^2 = (var + cov) / (2 var)
        'antiphase': Expect(np.sqrt((var_periodic - NU ** 2)
                                    / (2 * var_periodic)), 1e-3),
        'rhythmic': relative(from_c(rhythm / (NU * I2 + rhythm)), 0.05),
        'sync_regular': relative(from_c(cov_sr / var_periodic), 0.01),
        # independent neurons with unequal variances: chi^2 = 1/N exactly
        'async_regular': relative(1 / np.sqrt(N), 0.05),
    }


def chi_signals(case):
    return {'poisson': relative(1 / np.sqrt(N), 0.05),
            'identical': exact(1.0),
            'async_regular': relative(1 / np.sqrt(N), 0.05)}


def autocov(case):
    # period of the population rhythm (ms), to one lag (1 ms); NaN = no
    # autocorrelation peak above 0.1 (no rhythm)
    none = Expect(np.nan, 0.0)
    return {'poisson': none, 'identical': none, 'jittered': none,
            'async_regular': none,
            'antiphase': Expect(PERIOD / 2 * 1e3, 1.0),
            'rhythmic': Expect(1e3 / F0, 1.0),
            'sync_regular': Expect(PERIOD * 1e3, 1.0)}


def psd_floor(case):
    """Mean PSD over 200-400 Hz / (2 nu / N). Copies: the cross-spectrum
    of two copies is nu exp(-(2 pi f sigma)^2), times sinc^2(f dt) for the
    binning (aliases negligible). Tolerance 5%: the Welch average over
    ~200 bins x 39 segments has relative s.d. ~1%."""
    out = {'poisson': relative(1.0, 0.05), 'rhythmic': relative(1.0, 0.05)}
    if 'n_master' in case.known:
        scale = case.known['n_master'] / (NU * T)   # rate of the master
        if case.key == 'identical':
            out['identical'] = relative(N * scale, 0.05)
        else:
            f = np.arange(200, 401)
            shared = np.mean(np.exp(-(2 * np.pi * f * SIGMA_C) ** 2)
                             * sinc(f * BIN_RATE) ** 2)
            out['jittered'] = relative(scale * (1 + (N - 1) * shared), 0.05)
    return out


def f_peak(case):
    # Antiphase: two volleys per period, so the rate repeats every P/2 and
    # its spectrum has lines at multiples of 2/P = 40 Hz. All the spikes of
    # a volley fall in the same 1 ms bin, so the binned rate is an exact
    # comb and all its harmonics have the same power: f_peak may be any of
    # them. (The first version of this file expected 40 Hz, assuming the
    # harmonics decay; corrected after the first run, see README.md.)
    # In phase with jitter, the harmonics decay as exp(-(2 pi f sigma)^2):
    # the fundamental 1/P = 20 Hz is the largest.
    return {'antiphase': Expect(2 / PERIOD, 1.0, harmonic=True),
            'rhythmic': Expect(F0, 1.0),
            'sync_regular': Expect(1 / PERIOD, 1.0)}


def spectral_entropy(case):
    # flat spectrum: 1, minus the bias of a noisy estimate, about
    # 1 / (2 K_eff ln N_f) ~ 0.002 for 39 segments and 501 bins
    return {'poisson': Expect(1.0, 0.01), 'identical': Expect(1.0, 0.01)}


def spike_plv(case):
    # Uniform phases: the length of the mean of M unit vectors is Rayleigh,
    # mean sqrt(pi / (4M)), s.d. sqrt((4 - pi) / (4M)).
    # Rhythm: spike phase density (1 + m cos phi) / 2 pi gives PLV = m / 2,
    # times sinc(f0 dt) for the 1 ms samples of the phase and
    # exp(-sigma_phi^2 / 2) for the noise of the band-passed rate of N/2
    # neurons.
    counts = np.array([len(t) for t in case.trains[:N_SINGLE]])
    bias = np.mean(np.sqrt(np.pi / (4 * counts)))
    bias_sd = np.sqrt((4 - np.pi) / (4 * counts.mean()))
    rhythm = DEPTH / 2 * sinc(F0 * BIN_RATE) * np.exp(-phase_noise(N // 2) / 2)
    return {'poisson': statistical(bias, bias_sd, N_SINGLE),
            'async_regular': statistical(bias, bias_sd, N_SINGLE),
            # a neuron fires at the same point of a periodic signal
            'antiphase': Expect(1.0, 0.01),
            'rhythmic': statistical(rhythm, np.sqrt(1 / (2 * counts.mean())),
                                    N_SINGLE)}


def lfp_phenomenological(case):
    """Var(w_E S_E + w_I S_I) in units of the independent-Poisson value.
    With sampled kernels k(t) = exp(-t/tau)/tau, sum_k k1 k2 dt =
    (dt / (tau1 tau2)) / (1 - exp(-dt/tau1 - dt/tau2)) =: D(tau1, tau2).
    Tolerance: ~T / (2 tau_I) independent samples, relative s.d. sqrt(2/n)."""
    D = lambda t1, t2: (DT / (t1 * t2)) / (1 - np.exp(-DT / t1 - DT / t2))
    NI = N - NE
    poisson = NU * (W_E ** 2 * D(TAU_E, TAU_E) / NE
                    + W_I ** 2 * D(TAU_I, TAU_I) / NI)
    rel = Z * np.sqrt(2 * 2 * TAU_I / T)
    # identical: S_E and S_I filter the same train
    identical = NU * (W_E ** 2 * D(TAU_E, TAU_E) + W_I ** 2 * D(TAU_I, TAU_I)
                      + 2 * W_E * W_I * D(TAU_E, TAU_I))
    # rhythm: the 140 Hz modulation through the sampled filters
    gain = lambda tau: (DT / tau) / (1 - np.exp(-DT / tau)
                                     * np.exp(-2j * np.pi * F0 * DT))
    rhythm = (NU * DEPTH) ** 2 / 2 * np.abs(W_E * gain(TAU_E)
                                           + W_I * gain(TAU_I)) ** 2
    return {'poisson': relative(1.0, rel),
            'identical': relative(identical / poisson, rel),
            'rhythmic': relative(1 + rhythm / poisson, rel)}


def lfp_synaptic(case):
    # every spike reaches each of its targets exactly once
    return {key: exact(1.0) for key in
            ('poisson', 'identical', 'jittered', 'antiphase', 'rhythmic',
             'sync_regular', 'async_regular')}


def coherence(case):
    """Coherence at 140 Hz of the rates of the two halves. Unrelated
    signals: ~1/K_eff, distributed like Beta(1, K - 1) (s.d. ~ mean).
    Shared part S and private noise n per half: (S / (S + n))^2, s.d.
    ~ sqrt(2 / K) C^(1/2) (1 - C)."""
    K, K_eff = welch_segments()
    out = {'poisson': statistical(1 / K_eff, 1 / K_eff),
           'async_regular': statistical(1 / K_eff, 1 / K_eff),
           'identical': exact(1.0),
           'antiphase': exact(1.0)}      # both halves hold the same trains
    # copies: shared S = nu exp(-(2 pi f sigma)^2) sinc^2, private nu, both
    # averaged over N/2 copies
    S = np.exp(-(2 * np.pi * F0 * SIGMA_C) ** 2) * sinc(F0 * BIN_RATE) ** 2
    C = (S / (S + (1 - S) * 2 / N)) ** 2
    out['jittered'] = statistical(C, np.sqrt(2 / K) * np.sqrt(C) * (1 - C))
    # rhythm: a line of variance (nu m sinc)^2 / 2 spread over the 1.5 Hz
    # noise bandwidth of the Hann window, against 2 nu / (N/2) per half
    S = (NU * DEPTH * sinc(F0 * BIN_RATE)) ** 2 / 2 / (1.5 / SEGMENT)
    C = (S / (S + 2 * NU / (N / 2))) ** 2
    out['rhythmic'] = Expect(C, 0.01)
    return out


def continuous_plv(case):
    # each half's phase has noise of variance s2 = phase_noise(N/2): the
    # phase difference has variance 2 s2, so PLV = E[cos] = exp(-s2)
    return {'identical': exact(1.0), 'antiphase': exact(1.0),
            'rhythmic': Expect(np.exp(-phase_noise(N // 2)), 0.01)}


# =============================================================================

EXPECTATIONS = {
    'rate': rate, 'isi_hist': isi_hist, 'cv_isi': cv_isi, 'cv2': cv2,
    'lv': lv, 'ccg': ccg, 'pearson': pearson, 'sttc': sttc, 'vp': vp,
    'vr': vr, 'isi_distance': isi_distance, 'spike_distance': spike_distance,
    'binned_rate': binned_rate, 'kernel_rate': kernel_rate, 'chi': chi,
    'chi_signals': chi_signals, 'autocov': autocov, 'psd_welch': psd_floor,
    'psd_multitaper': psd_floor, 'f_peak': f_peak,
    'spectral_entropy': spectral_entropy, 'spike_plv': spike_plv,
    'lfp_phenomenological': lfp_phenomenological,
    'lfp_synaptic': lfp_synaptic, 'lfp_rate': kernel_rate,
    'coherence': coherence, 'continuous_plv': continuous_plv,
}


def expected(check_key, case):
    """The expectation of a check on a case, or None (no closed form)."""
    return EXPECTATIONS[check_key](case).get(case.key)
