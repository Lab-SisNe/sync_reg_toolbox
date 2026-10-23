# Returns the power spectral density of a signal (Welch or multitaper) and
# its dominant oscillation frequency

"""
Power spectral density (PSD) and dominant frequency - user guide
================================================================

Metric
    S_yy(f): how the variance of a continuous signal y(t) (e.g. a population
    rate or an LFP proxy) is distributed over frequencies. The raw
    periodogram |y~(f)|^2 / T is too noisy, so two averaged estimators are
    provided:
    - Welch: periodograms of overlapping, Hann-windowed segments, averaged
      (resolution 1 / segment length);
    - multitaper (Thomson): the whole signal multiplied by K orthogonal
      Slepian tapers, periodograms averaged (resolution +-W, K = 2TW - 1).
    f_peak, the dominant oscillation frequency, is the frequency of the
    largest spectral peak in a chosen range.

Functions
    psd(signal, dt, segment_length)
        (f, S) by Welch's method
    multitaper_psd(signal, dt, half_bandwidth)
        (f, S) by the multitaper method, half-bandwidth W in Hz
    peak_frequency(f, psd, f_min, f_max)
        f_peak: largest local maximum with f_min <= f <= f_max (NaN if none)

Example
    from measures.PSD import psd, multitaper_psd, peak_frequency
    f, S = psd(rate, dt=1e-4, segment_length=0.4)
    f, S = multitaper_psd(rate, dt=1e-4, half_bandwidth=2.0)
    f_peak = peak_frequency(f, S, 1, 200)

Notes
    dt and segment_length in seconds, f in Hz, S in (signal units)^2/Hz,
    one-sided (the integral of S over f >= 0 is the variance). The mean is
    removed. Every estimated spectrum has ripples, so f_peak is only
    meaningful when the spectrum has a clear peak; its precision is the
    frequency resolution.
"""

import numpy as np
from scipy.signal import find_peaks, welch
from scipy.signal.windows import dpss


def psd(signal, dt, segment_length):
    """Power spectral density of a signal sampled every dt, by Welch's
    method.

    signal         : 1D array, sampled at regular time steps
    dt             : time between samples (seconds); sets the sampling
                     frequency 1/dt, so the PSD goes up to 1/(2*dt) Hz
    segment_length : length of each Welch segment (seconds); sets the
                     frequency resolution 1/segment_length Hz

    The signal is split into segments of segment_length overlapping by 50%;
    each segment has its mean removed and a Hann window applied, and the
    periodograms of all segments are averaged (scipy.signal.welch
    defaults). Returns (f, psd), with f in Hz and psd in
    (units of signal)^2/Hz.
    """
    signal = np.asarray(signal)
    n_per_segment = int(round(segment_length / dt))
    if n_per_segment > len(signal):
        raise ValueError("segment_length is longer than the signal")
    return welch(signal, fs=1 / dt, nperseg=n_per_segment)


def multitaper_psd(signal, dt, half_bandwidth):
    """Power spectral density of a signal sampled every dt, by Thomson's
    multitaper method.

    signal         : 1D array, sampled at regular time steps
    dt             : time between samples (seconds)
    half_bandwidth : W (Hz), the frequency resolution: the spectrum is
                     smoothed over [f - W, f + W]. With T the signal
                     duration, K = 2TW - 1 Slepian (DPSS) tapers are used,
                     so a larger W averages more tapers (lower variance)
                     at the cost of resolution.

    The whole signal (mean removed) is multiplied by each of the K
    orthogonal Slepian tapers h_k (unit energy), and the periodograms
    dt |FFT(h_k x)|^2 are averaged; the one-sided spectrum doubles all
    frequencies except 0 and Nyquist. Returns (f, psd), with f in Hz and
    psd in (units of signal)^2/Hz, like psd().
    """
    x = np.asarray(signal, dtype=float)
    x = x - x.mean()
    n = len(x)
    NW = n * dt * half_bandwidth                # time-bandwidth product T W
    K = int(np.floor(2 * NW)) - 1
    if K < 1:
        raise ValueError("half_bandwidth too small for the signal length: "
                         "need 2 T W >= 2")
    tapers = dpss(n, NW, Kmax=K)                # shape (K, n), unit energy
    spectra = np.abs(np.fft.rfft(tapers * x, axis=-1)) ** 2 * dt
    S = spectra.mean(axis=0)
    S[1:] *= 2                                  # one-sided spectrum
    if n % 2 == 0:
        S[-1] /= 2                              # Nyquist bin is not doubled
    return np.fft.rfftfreq(n, dt), S


def peak_frequency(f, psd, f_min, f_max):
    """Dominant oscillation frequency f_peak: the frequency of the largest
    spectral peak (local maximum) with f_min <= f <= f_max (Hz).

    f, psd : frequencies and power, e.g. as returned by psd or
             multitaper_psd

    Only local maxima of the whole spectrum count, so a range edge is not
    reported just because the power is highest there. Returns NaN if there
    is no local maximum in the range. f_peak is only meaningful if the
    spectrum has a real peak: on a spectrum without one (e.g. power simply
    decreasing with frequency) the largest local maximum is a ripple of the
    estimate, usually near f_min, so always look at the spectrum.
    """
    f = np.asarray(f)
    psd = np.asarray(psd)
    peaks, _ = find_peaks(psd)
    peaks = peaks[(f[peaks] >= f_min) & (f[peaks] <= f_max)]
    if len(peaks) == 0:
        return np.nan
    return f[peaks[np.argmax(psd[peaks])]]
