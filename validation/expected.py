"""
Analytical values: what each measure should give on each case.

Every value is derived from how the case was built (cases.py), never from
running a measure. Values that hold on average (e.g. CV = 1 for Poisson
trains) differ from a finite sample by sampling noise; identities (e.g.
identical trains have distance 0) hold exactly. A missing entry means that
there is no closed form.

Spike times are rounded to the grid DT, which adds a uniform error of
variance DT^2 / 12 to every jittered spike: jitter values below include it
(sigma_eff).

Notation: Phi = standard normal CDF, sinc(x) = sin(pi x) / (pi x).
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfreqz
from scipy.special import erfc, i0e, i1e
from scipy.stats import norm

from cases import DEPTH, DT, F0, JITTER_COPIES, N, NU, PERIOD, T
from comparisons import (APERIODIC_RANGE, BIN_FANO, BIN_PEARSON, BIN_RATE,
                         CCG_WINDOW, DELTA_STTC, H, N_SINGLE, NE, PLV_BAND,
                         SEGMENT, T_KURAMOTO, TAU_APERIODIC, TAU_E, TAU_I,
                         TAU_VR, W_E, W_I)


@dataclass
class AnyMultiple:
    """The expected value is any multiple k * of (k = 1, 2, ...)."""
    of: float


NO_RHYTHM = np.nan          # autocovariance: no peak expected


def sigma_eff(sigma):
    """Jitter s.d. including the rounding to the DT grid."""
    return np.sqrt(sigma ** 2 + DT ** 2 / 12)


def sinc(x):
    return np.sinc(x)               # numpy's sinc is sin(pi x) / (pi x)


SIGMA_C = sigma_eff(JITTER_COPIES)      # jittered copies (case C)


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


def filter_gain(bin_size=BIN_RATE):
    """|H(f)|^4 of the band-pass of PLV.instantaneous_phase and of PPC
    (4th-order Butterworth applied forward and backward) for a signal in
    bins of bin_size, on a fine frequency grid."""
    fs = 1 / bin_size
    sos = butter(4, [PLV_BAND[0] / (fs / 2), PLV_BAND[1] / (fs / 2)],
                 btype='band', output='sos')
    f, h = sosfreqz(sos, worN=20000, fs=fs)
    return f, np.abs(h) ** 4


def phase_noise(n_neurons, bin_size=BIN_RATE):
    """Variance of the phase error of the band-passed rate of n_neurons
    Poisson neurons sharing the 140 Hz rhythm, in bins of bin_size:
    noise / (2 signal), with the one-sided shot-noise density
    2 nu / n_neurons integrated over the filter, and the rhythm of
    variance (nu m sinc(f0 bin_size))^2 / 2."""
    f, gain = filter_gain(bin_size)
    noise = 2 * NU / n_neurons * np.trapezoid(gain, f)
    signal = (NU * DEPTH * sinc(F0 * bin_size)) ** 2 / 2 \
        * np.interp(F0, f, gain)
    return noise / (2 * signal)


def rhythm_plv(n_neurons, bin_size):
    """PLV of a neuron of the rhythmic case to the phase of the band-passed
    rate of n_neurons other neurons in bins of bin_size, the phase taken at
    the bin of each spike: spike phase density (1 + m cos phi) / 2 pi gives
    m / 2, times sinc(f0 bin_size) for the position of the spike in its bin
    and exp(-sigma_phi^2 / 2) for the noise of the rate (phase_noise)."""
    return DEPTH / 2 * sinc(F0 * bin_size) \
        * np.exp(-phase_noise(n_neurons, bin_size) / 2)


def mean_resultant(c, n):
    """E|1/n sum_j exp(i psi_j)| for n independent phases whose arrows have
    mean c: the sum is c plus an error of variance (1 - |c|^2) / n, taken
    as complex Gaussian, so its length has a Rice distribution, of mean
    s sqrt(pi/2) L_1/2(-|c|^2 / (2 s^2)), s^2 = (1 - |c|^2) / (2 n). For
    uniform phases (c = 0), sqrt(pi / (4 n))."""
    c = np.abs(c)
    s2 = (1 - c ** 2) / (2 * n)
    x = c ** 2 / (4 * s2)
    return np.sqrt(s2 * np.pi / 2) * ((1 + 2 * x) * i0e(x) + 2 * x * i1e(x))


def rhythm_mean_arrow(t, n_s=2000, n_x=801, s_max=0.8):
    """Mean arrow c(t) = E[exp(2 pi i A / (A + B))] of the phase
    (kuramoto.neuron_phase) of a neuron of the rhythmic case at time t, with A the
    time since its last spike and B the time to its next one. For a
    Poisson process A and B are independent, with densities
        p_A(a) = lam(t - a) exp(-Lam(t - a, t)),
        p_B(b) = lam(t + b) exp(-Lam(t, t + b)),
    lam the rate and Lam(t1, t2) its integral from t1 to t2. Integrated in
    s = a + b and x = a / s (da db = s ds dx), up to s_max
    (exp(-nu s_max) ~ 1e-7). For a constant rate, x is uniform and c = 0."""
    w = 2 * np.pi * F0
    lam = lambda u: NU * (1 + DEPTH * np.cos(w * u))
    Lam = lambda t1, t2: NU * (t2 - t1) + NU * DEPTH / w \
        * (np.sin(w * t2) - np.sin(w * t1))
    s = (np.arange(n_s) + 0.5) * s_max / n_s
    x = np.linspace(0, 1, n_x)
    a, b = x[None, :] * s[:, None], (1 - x[None, :]) * s[:, None]
    p = lam(t - a) * np.exp(-Lam(t - a, t)) * lam(t + b) * np.exp(-Lam(t, t + b))
    inner = np.trapezoid(p * np.exp(2j * np.pi * x[None, :]), x, axis=1)
    return np.sum(s * inner) * s_max / n_s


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
    n_master = case.known.get('n_master', 0)
    return {'poisson': NU,
            'identical': n_master / T,
            'jittered': n_master / T,
            'antiphase': NU,
            'rhythmic': NU}


def isi_hist(case):
    # Poisson: exponential ISIs, P(ISI < 1 / (2 nu)) = 1 - exp(-1/2)
    p = 1 - np.exp(-0.5)
    return {'poisson': p, 'identical': p, 'jittered': p, 'antiphase': 0.0}


def cv_isi(case):
    # Poisson: exponential ISIs, CV = 1. A jittered copy of a Poisson train
    # is again Poisson. Periodic: all ISIs equal, CV = 0.
    return {'poisson': 1.0, 'identical': 1.0, 'jittered': 1.0,
            'antiphase': 0.0}


def cv2(case):
    # Poisson: for two independent exponential ISIs, (I1 - I2)/(I1 + I2) is
    # uniform on (-1, 1), so each term 2|x| has mean 1
    return {'poisson': 1.0, 'identical': 1.0, 'jittered': 1.0,
            'antiphase': 0.0}


def lv(case):
    # Poisson: 3 x^2 with x uniform on (-1, 1) has mean 1
    return {'poisson': 1.0, 'identical': 1.0, 'jittered': 1.0,
            'antiphase': 0.0}


def fano_factor(case):
    """Fano factor of the counts in windows of width w = BIN_FANO. Poisson
    counts: 1 (a jittered copy of a Poisson train is again Poisson).
    Rhythm: window k holds Poisson counts of mean
        Lambda_k = nu w + nu m (sin(2 pi f0 (k + 1) w) - sin(2 pi f0 k w))
                   / (2 pi f0),
    so F = 1 + Var_k(Lambda_k) / mean(Lambda_k). A 100 ms window holds 14
    whole cycles of 140 Hz, so Lambda_k = nu w in every window and F = 1."""
    edges = np.arange(int(round(T / BIN_FANO)) + 1) * BIN_FANO
    Lam = NU * BIN_FANO + NU * DEPTH * np.diff(np.sin(2 * np.pi * F0 * edges)) \
        / (2 * np.pi * F0)
    return {'poisson': 1.0, 'identical': 1.0, 'jittered': 1.0,
            # antiphase: w = 2P, so every window holds exactly 2 spikes
            # (none on an edge): the counts do not vary
            'antiphase': 0.0,
            'rhythmic': 1 + Lam.var(ddof=1) / Lam.mean()}


# =============================================================================
# Pairwise measures (mean over the pairs)
# =============================================================================

def ccg(case):
    """Normalized correlogram in the 1 ms bin at zero lag (W = 1 ms)."""
    W = CCG_WINDOW
    # rhythm: R / nu^2 = 1 + (m^2 / 2) cos(2 pi f0 tau), averaged over the
    # 10 lags of the bin
    lags = np.arange(-5, 5) * DT
    out = {'poisson': 1.0,
           'antiphase': 0.0,       # no spike of B within 0.5 ms of A
           'rhythmic': 1 + DEPTH ** 2 / 2
           * np.mean(np.cos(2 * np.pi * F0 * lags))}
    if 'n_master' in case.known:
        n = case.known['n_master']
        if case.key == 'identical':
            # n self-pairs at lag 0, plus chance pairs in the 9 other lags
            # (no two spikes of a train share a step)
            chance = n * (n / T) * 9 * DT
            out['identical'] = (n + chance) / (T * W * (n / T) ** 2)
        else:
            # the two copies of a spike differ by U ~ N(0, 2 sigma^2): a
            # fraction q falls in the bin; plus chance pairs at rate nu^2
            s = np.sqrt(2) * SIGMA_C
            q = norm.cdf((W / 2 - DT / 2) / s) - norm.cdf((-W / 2 - DT / 2) / s)
            out['jittered'] = q * T / (n * W) + 1
    return out


def pearson(case):
    p = NU * BIN_PEARSON                        # mean count per bin
    # rhythm: the mean count of a bin varies with its phase, with variance
    # V = (nu m sin(pi f0 dt) / (pi f0))^2 / 2; rho = V / (nu dt + V)
    V = (NU * DEPTH * np.sin(np.pi * F0 * BIN_PEARSON) / (np.pi * F0)) ** 2 / 2
    return {'poisson': 0.0,
            'identical': 1.0,
            'jittered': same_bin_correlation(BIN_PEARSON, np.sqrt(2) * SIGMA_C),
            # antiphase: never in the same bin, so Cov = -p^2, Var = p(1 - p)
            'antiphase': -p / (1 - p),
            'rhythmic': V / (p + V)}


def sttc(case):
    # On the DT grid (sync_reg is called with dt=DT) a tile covers the 2K + 1
    # steps within Delta of a spike, a width 2 Delta + DT: half-width D.
    D = DELTA_STTC + DT / 2
    # rhythm: with Lambda(t) the expected number of B spikes in [t-D, t+D],
    # T_B = <1 - exp(-Lambda)>_t and P_A = <rate (1 - exp(-Lambda))>_t / nu
    t = np.linspace(0, 1 / F0, 2001)[:-1]
    rate = NU * (1 + DEPTH * np.cos(2 * np.pi * F0 * t))
    Lam = 2 * D * NU + NU * DEPTH / (np.pi * F0) * np.sin(2 * np.pi * F0 * D) \
        * np.cos(2 * np.pi * F0 * t)
    T_B = np.mean(1 - np.exp(-Lam))
    P_A = np.mean(rate * (1 - np.exp(-Lam))) / NU
    return {'poisson': 0.0,
            'identical': 1.0,
            # antiphase: no spike of B within 5 ms of A (P_A = 0); the tiles
            # of B cover 2 D / P of the time
            'antiphase': -2 * D / PERIOD,
            'rhythmic': (P_A - T_B) / (1 - P_A * T_B)}


def vp(case):
    return {'identical': 0.0,
            # antiphase: a 25 ms shift costs 2.5 > 2, so every spike is
            # deleted and re-inserted: d = n_A + n_B
            'antiphase': 1.0}


def vr(case):
    # Shown: d / sqrt(n), n the mean spike count of the pair, with
    # d^2 = (S_AA + S_BB - 2 S_AB) / 2 and S_XY = sum_ij exp(-|x_i - y_j| / tau).
    # Independent equal-rate trains: E[d^2] = (n_A + n_B) / 2 (chance terms
    # cancel), so 1.
    # Copies differing by U: d^2 / n = 1 - E[exp(-|U| / tau)].
    # Antiphase periodic: d^2 / n = coth(a/2) - 1/sinh(a/2) = tanh(a/4),
    # a = P / tau (sums of exp(-|k| a) and exp(-|k + 1/2| a)).
    s = np.sqrt(2) * SIGMA_C
    return {'poisson': 1.0,
            'identical': 0.0,
            'jittered': np.sqrt(1 - exp_lag_average(s, TAU_VR)),
            'antiphase': np.sqrt(np.tanh(PERIOD / (4 * TAU_VR))),
            'rhythmic': 1.0}


def isi_distance(case):
    # Poisson: the ISI containing t is length-biased, Gamma(2, nu); for two
    # independent ones X/(X+Y) ~ Beta(2, 2) and E[1 - min/max] = 1/2.
    # Antiphase: identical intervals everywhere, edges included (auxiliary
    # spikes make the edge intervals equal to the period).
    return {'poisson': 0.5, 'identical': 0.0, 'antiphase': 0.0}


def spike_distance(case):
    # antiphase: S(t) = shift / period
    return {'identical': 0.0, 'antiphase': 0.5}


# =============================================================================
# Population measures
# =============================================================================

def binned_rate(case):
    """Population Fano factor F = Var(C) / E[C] of the counts C per 1 ms
    bin."""
    w = BIN_RATE
    return {'poisson': 1.0,
            # identical: C = N c with c Poisson, so F = N
            'identical': float(N),
            # jittered: two copies share a bin with correlation rho(w)
            'jittered': 1 + (N - 1) * same_bin_correlation(
                w, np.sqrt(2) * SIGMA_C),
            # antiphase: N/2 spikes in 2 bins of every 50: F = N (1/2 - nu w)
            'antiphase': N * (0.5 - NU * w),
            # rhythm: F = 1 + N w Var_t(rate) / nu, the bin-averaged rhythm
            # having amplitude nu m sinc(f0 w)
            'rhythmic': 1 + N * w * (NU * DEPTH * sinc(F0 * w)) ** 2 / 2 / NU}


def kernel_rate(case):
    """Var(r_h) in units of the Poisson value nu int K^2 / N, with
    int K^2 = 1/(2 sqrt(pi) h) =: I2. Two copies of a spike shifted by U
    overlap by (K*K)(U) = N(U; 0, 2h^2): for U ~ N(0, 2 sigma^2) their
    correlation is c = 1 / sqrt(1 + sigma^2 / h^2)."""
    I2 = 1 / (2 * np.sqrt(np.pi) * H)
    var_periodic = NU * I2 - NU ** 2          # one periodic neuron
    rhythm = (NU * DEPTH) ** 2 / 2 * np.exp(-(2 * np.pi * F0 * H) ** 2)
    return {'poisson': 1.0,
            'identical': float(N),
            'jittered': 1 + (N - 1) / np.sqrt(1 + SIGMA_C ** 2 / H ** 2),
            # antiphase: r_h = (u_A + u_B) / 2, cov(u_A, u_B) = -nu^2
            'antiphase': (var_periodic - NU ** 2) / 2 * N / (NU * I2),
            'rhythmic': 1 + N * rhythm / (NU * I2)}


def chi(case):
    """chi^2 = 1/N + (1 - 1/N) c, c the correlation of two filtered
    neurons (same kernel algebra as kernel_rate)."""
    I2 = 1 / (2 * np.sqrt(np.pi) * H)
    from_c = lambda c: np.sqrt(1 / N + (1 - 1 / N) * c)
    var_periodic = NU * I2 - NU ** 2
    rhythm = (NU * DEPTH) ** 2 / 2 * np.exp(-(2 * np.pi * F0 * H) ** 2)
    return {'poisson': 1 / np.sqrt(N),
            'identical': 1.0,
            'jittered': from_c(1 / np.sqrt(1 + SIGMA_C ** 2 / H ** 2)),
            # two clusters of identical neurons: chi^2 = (var + cov) / (2 var)
            'antiphase': np.sqrt((var_periodic - NU ** 2) / (2 * var_periodic)),
            'rhythmic': from_c(rhythm / (NU * I2 + rhythm))}


def chi_signals(case):
    return {'poisson': 1 / np.sqrt(N), 'identical': 1.0}


def kuramoto(case):
    """Time average of rho(t) over [T_KURAMOTO, T - T_KURAMOTO), where every
    neuron has a phase. Independent neurons whose arrows have mean c(t)
    give E[rho(t)] = mean_resultant(c(t), N).
    - Poisson: the fraction A / (A + B) of the interval elapsed at t (A, B
      independent exponentials) is uniform, so c = 0.
    - Identical: all phases equal, 1. Antiphase: two equal groups at phases
      psi and psi + pi, 0.
    - Rhythm: c(t) from rhythm_mean_arrow over one cycle of 140 Hz (|c| is
      below 0.01: the phase counts each neuron's own spikes, which skip
      most cycles).
    - Jittered copies: copy j has spikes t_m + e_jm, e ~ N(0, sigma^2). At
      time t, a fraction u into the master's interval of length I, its
      phase error is, to first order in sigma / I,
          delta = -2 pi ((1 - u) e_m + u e_(m+1)) / I,
      Gaussian of variance (2 pi sigma / I)^2 ((1 - u)^2 + u^2), so
      c = exp(-var / 2), averaged over the master's own intervals. The
      first order fails for intervals of a few sigma, where the spikes of a
      copy can swap order."""
    out = {'poisson': mean_resultant(0.0, N), 'identical': 1.0,
           'antiphase': 0.0}
    if case.key == 'rhythmic':
        t = np.arange(16) / 16 / F0
        out['rhythmic'] = np.mean([mean_resultant(rhythm_mean_arrow(u), N)
                                   for u in t])
    if case.key == 'jittered':
        master = case.known['master']
        t = np.arange(int(round(T_KURAMOTO / DT)),
                      int(round((T - T_KURAMOTO) / DT))) * DT
        m = np.searchsorted(master, t, side='right') - 1
        I = master[m + 1] - master[m]
        u = (t - master[m]) / I
        var = (2 * np.pi * SIGMA_C / I) ** 2 * ((1 - u) ** 2 + u ** 2)
        out['jittered'] = np.mean(mean_resultant(np.exp(-var / 2), N))
    return out


def autocov(case):
    # period of the population rhythm (ms)
    return {'poisson': NO_RHYTHM, 'identical': NO_RHYTHM,
            'jittered': NO_RHYTHM,
            'antiphase': PERIOD / 2 * 1e3,     # two volleys per period
            'rhythmic': 1e3 / F0}


def psd_floor(case):
    """Mean PSD over 200-400 Hz / (2 nu / N). Copies: the cross-spectrum
    of two copies is nu exp(-(2 pi f sigma)^2), times sinc^2(f dt) for the
    binning (aliases negligible)."""
    out = {'poisson': 1.0, 'rhythmic': 1.0}
    if 'n_master' in case.known:
        scale = case.known['n_master'] / (NU * T)   # rate of the master
        if case.key == 'identical':
            out['identical'] = N * scale
        else:
            f = np.arange(200, 401)
            shared = np.mean(np.exp(-(2 * np.pi * f * SIGMA_C) ** 2)
                             * sinc(f * BIN_RATE) ** 2)
            out['jittered'] = scale * (1 + (N - 1) * shared)
    return out


def f_peak(case):
    # Antiphase: two volleys per period, so the rate repeats every P/2 and
    # its spectrum has lines at multiples of 2/P = 40 Hz. All the spikes of
    # a volley fall in the same 1 ms bin, so the binned rate is an exact
    # comb and all its harmonics have the same power: f_peak may be any of
    # them.
    return {'antiphase': AnyMultiple(2 / PERIOD), 'rhythmic': F0}


def spectral_entropy(case):
    # flat spectrum: 1 (a noisy estimate of it gives slightly less)
    return {'poisson': 1.0, 'identical': 1.0}


def spike_plv(case):
    # Uniform phases: the length of the mean of M unit vectors is
    # sqrt(pi / (4M)) on average.
    # Rhythm: spike phase density (1 + m cos phi) / 2 pi gives PLV = m / 2,
    # times sinc(f0 dt) for the 1 ms samples of the phase and
    # exp(-sigma_phi^2 / 2) for the noise of the band-passed rate of N/2
    # neurons.
    counts = np.array([len(t) for t in case.trains[:N_SINGLE]])
    return {'poisson': np.mean(np.sqrt(np.pi / (4 * counts))),
            # a neuron fires at the same point of a periodic signal
            'antiphase': 1.0,
            'rhythmic': rhythm_plv(N // 2, BIN_RATE)}


def ppc(case):
    # The PPC estimates PLV^2 without bias, whatever the number of spikes.
    # Poisson: the rate of the other neurons is independent of the
    # neuron's spikes, so 0. Antiphase: that rate is periodic and the
    # neuron fires once per period, always at the same point, so all its
    # spike phases are equal: 1. Rhythm: the PLV against the rate of the
    # other N - 1 neurons in bins of DT.
    return {'poisson': 0.0, 'antiphase': 1.0,
            'rhythmic': rhythm_plv(N - 1, DT) ** 2}


def ppc_pairs(case):
    # E[PPC_ij] = PLV_i PLV_j cos(phi_i - phi_j), phi the preferred phases.
    # Antiphase pairs: without i and j the rate of the others has two equal
    # volleys per period, so its band-passed phase is the same at both
    # volleys: i and j are locked at the same phase, 1. Rhythm: as ppc,
    # against the rate of the other N - 2 neurons.
    return {'poisson': 0.0, 'antiphase': 1.0,
            'rhythmic': rhythm_plv(N - 2, DT) ** 2}


def lfp_phenomenological(case):
    """Var(w_E S_E + w_I S_I) in units of the independent-Poisson value.
    With sampled kernels k(t) = exp(-t/tau)/tau, sum_k k1 k2 dt =
    (dt / (tau1 tau2)) / (1 - exp(-dt/tau1 - dt/tau2)) =: D(tau1, tau2)."""
    D = lambda t1, t2: (DT / (t1 * t2)) / (1 - np.exp(-DT / t1 - DT / t2))
    NI = N - NE
    poisson = NU * (W_E ** 2 * D(TAU_E, TAU_E) / NE
                    + W_I ** 2 * D(TAU_I, TAU_I) / NI)
    # identical: S_E and S_I filter the same train
    identical = NU * (W_E ** 2 * D(TAU_E, TAU_E) + W_I ** 2 * D(TAU_I, TAU_I)
                      + 2 * W_E * W_I * D(TAU_E, TAU_I))
    # rhythm: the 140 Hz modulation through the sampled filters
    gain = lambda tau: (DT / tau) / (1 - np.exp(-DT / tau)
                                     * np.exp(-2j * np.pi * F0 * DT))
    rhythm = (NU * DEPTH) ** 2 / 2 * np.abs(W_E * gain(TAU_E)
                                           + W_I * gain(TAU_I)) ** 2
    return {'poisson': 1.0,
            'identical': identical / poisson,
            'rhythmic': 1 + rhythm / poisson}


def lfp_synaptic(case):
    # every spike reaches each of its E targets exactly once
    return {key: 1.0 for key in
            ('poisson', 'identical', 'jittered', 'antiphase', 'rhythmic')}


def coherence(case):
    """Coherence at 140 Hz of the rates of the two halves. Unrelated
    signals: ~1/K_eff. Shared part S and private noise n per half:
    (S / (S + n))^2."""
    _, K_eff = welch_segments()
    # copies: shared S = nu exp(-(2 pi f sigma)^2) sinc^2, private nu, both
    # averaged over N/2 copies
    S = np.exp(-(2 * np.pi * F0 * SIGMA_C) ** 2) * sinc(F0 * BIN_RATE) ** 2
    copies = (S / (S + (1 - S) * 2 / N)) ** 2
    # rhythm: a line of variance (nu m sinc)^2 / 2 spread over the 1.5 Hz
    # noise bandwidth of the Hann window, against 2 nu / (N/2) per half
    S = (NU * DEPTH * sinc(F0 * BIN_RATE)) ** 2 / 2 / (1.5 / SEGMENT)
    return {'poisson': 1 / K_eff,
            'identical': 1.0,
            'jittered': copies,
            'antiphase': 1.0,            # both halves hold the same trains
            'rhythmic': (S / (S + 2 * NU / (N / 2))) ** 2}


def continuous_plv(case):
    # each half's phase has noise of variance s2 = phase_noise(N/2): the
    # phase difference has variance 2 s2, so PLV = E[cos] = exp(-s2)
    return {'identical': 1.0, 'antiphase': 1.0,
            'rhythmic': np.exp(-phase_noise(N // 2))}


# =============================================================================
# Aperiodic exponent and spectral prominence (of comparisons.filtered_rate)
# =============================================================================

def exp_filter_gain(f, tau=TAU_APERIODIC):
    """|H(f)|^2 of the causal exponential exp(-t/tau)/tau sampled every DT,
        H(f) = (DT / tau) / (1 - exp(-DT / tau) exp(-2 pi i f DT)),
    within 0.2% of the Lorentzian 1 / (1 + (2 pi f tau)^2) (up to a
    constant) below 200 Hz."""
    a = np.exp(-DT / tau)
    return np.abs((DT / tau) / (1 - a * np.exp(-2j * np.pi * f * DT))) ** 2


def rhythm_line_ratio():
    """Line / shot-noise floor of the Welch PSD of the rhythmic population
    rate at the bin of f0, spikes on the DT grid: the rhythm, of variance
    (nu m sinc(f0 DT))^2 / 2, over the 1.5 / SEGMENT Hz noise bandwidth of
    the Hann window, against the one-sided floor 2 nu / N."""
    line = (NU * DEPTH * sinc(F0 * DT)) ** 2 / 2 / (1.5 / SEGMENT)
    return line / (2 * NU / N)


def aperiodic(case):
    """Knee model log10 S = b - log10(k + f^alpha). The spikes have a flat
    spectrum (independent Poisson trains, or one Poisson train copied), so
    the spectrum of the filtered rate is the Lorentzian of the filter:
    alpha = 2, knee k = (2 pi tau)^-2. In the rhythmic case the 140 Hz line
    is fitted as a peak. Jittered copies: the shared part falls as
    exp(-(2 pi f sigma)^2), not a power law; antiphase: lines only."""
    return {'poisson': 2.0, 'identical': 2.0, 'rhythmic': 2.0}


def aperiodic_loglog(case):
    """Least-squares slope of log S against log f over the bins of
    1-200 Hz, S the expected spectrum: exp_filter_gain times a flat floor,
    plus in the rhythmic case the 140 Hz line, which the Hann window puts
    in the bin of f0 and a quarter of it in each neighbouring bin. The line
    runs through the knee, so it is flatter than the background above the
    knee (alpha < 2)."""
    lo, hi = APERIODIC_RANGE
    f = np.arange(int(round(lo * SEGMENT)), int(round(hi * SEGMENT)) + 1) \
        / SEGMENT
    floor = np.ones_like(f)
    rhythm = floor.copy()
    k = np.argmin(np.abs(f - F0))
    rhythm[k - 1:k + 2] += rhythm_line_ratio() * np.array([0.25, 1.0, 0.25])

    def slope(S):
        x, y = np.log(f), np.log(exp_filter_gain(f) * S)
        return -np.sum((x - x.mean()) * (y - y.mean())) \
            / np.sum((x - x.mean()) ** 2)
    return {'poisson': slope(floor), 'identical': slope(floor),
            'rhythmic': slope(rhythm)}


def prominence(case):
    """O = P(f0) / P_bkg(f0) = 1 + line / floor at the bin of f0
    (rhythm_line_ratio): the gain of the filter multiplies both and
    cancels. Without a rhythm there is no peak, and O is the height of a
    ripple of the estimate."""
    return {'rhythmic': 1 + rhythm_line_ratio()}


# =============================================================================

EXPECTATIONS = {
    'rate': rate, 'isi_hist': isi_hist, 'cv_isi': cv_isi, 'cv2': cv2,
    'lv': lv, 'fano': fano_factor, 'ccg': ccg, 'pearson': pearson,
    'sttc': sttc, 'vp': vp,
    'vr': vr, 'isi_distance': isi_distance, 'spike_distance': spike_distance,
    'binned_rate': binned_rate, 'kernel_rate': kernel_rate, 'chi': chi,
    'chi_signals': chi_signals, 'kuramoto': kuramoto, 'autocov': autocov,
    'psd_welch': psd_floor, 'psd_multitaper': psd_floor, 'f_peak': f_peak,
    'spectral_entropy': spectral_entropy, 'spike_plv': spike_plv,
    'ppc': ppc, 'ppc_pairs': ppc_pairs,
    'lfp_phenomenological': lfp_phenomenological,
    'lfp_synaptic': lfp_synaptic, 'lfp_rate': kernel_rate,
    'coherence': coherence, 'continuous_plv': continuous_plv,
    'aperiodic': aperiodic, 'aperiodic_loglog': aperiodic_loglog,
    'prominence': prominence,
}


def expected(check_key, case):
    """The analytical value of a check on a case (a number, NO_RHYTHM or
    AnyMultiple), or None if there is no closed form."""
    return EXPECTATIONS[check_key](case).get(case.key)
