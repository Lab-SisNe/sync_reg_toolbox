"""
Power spectral density (PSD) and dominant frequency - user guide
================================================================

Metric
    S_yy(f): how the variance of a continuous signal y(t) (e.g. a
    population rate or an LFP proxy) is distributed over frequencies. The
    raw periodogram |y~(f)|^2 / T is too noisy, so it is averaged:
    - Welch (1967): periodograms of overlapping, Hann-windowed segments
      (resolution 1 / segment length);
    - multitaper (Thomson 1982): the whole signal multiplied by K orthogonal
      Slepian tapers (resolution +-W, K = 2TW - 1).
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
    from sync_reg_toolbox.measures.PSD import (
        psd, multitaper_psd, peak_frequency)
    f, S = psd(rate, dt=1e-4, segment_length=0.4)
    f, S = multitaper_psd(rate, dt=1e-4, half_bandwidth=2.0)
    f_peak = peak_frequency(f, S, 1, 200)

Notes
    dt and segment_length in seconds, f in Hz, S in (signal units)^2/Hz,
    one-sided (its integral over f >= 0 is the variance). The mean is
    removed. Every estimated spectrum has ripples, so f_peak means
    something only when the spectrum has a clear peak; its precision is
    the frequency resolution.
"""

import numpy as np
from scipy.signal import find_peaks, welch
from scipy.signal.windows import dpss

from sync_reg_toolbox.helpers.signals import welch_segment


def psd(signal, dt, segment_length):
    """PSD of a signal sampled every dt, by Welch's method (scipy's
    defaults): segments of segment_length seconds overlapping by 50%, each
    with its mean removed and a Hann window, periodograms averaged. The
    resolution is 1/segment_length Hz, up to 1/(2 dt) Hz. Returns (f, S)."""
    signal = np.asarray(signal)
    n_per_segment = welch_segment(len(signal), dt, segment_length)
    return welch(signal, fs=1 / dt, nperseg=n_per_segment)


def multitaper_psd(signal, dt, half_bandwidth):
    """PSD of a signal sampled every dt, by Thomson's multitaper method.

    half_bandwidth : W (Hz), the resolution: the spectrum is smoothed over
                     [f - W, f + W]. With T the duration of the signal,
                     K = 2TW - 1 Slepian (DPSS) tapers are used, so a
                     larger W averages more tapers (less variance) at the
                     cost of resolution.

    The signal (mean removed) is multiplied by each taper (unit energy),
    and the periodograms dt |FFT|^2 are averaged; the one-sided spectrum
    doubles every frequency but 0 and Nyquist. Returns (f, S).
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
    """f_peak: the frequency of the largest local maximum of the spectrum
    with f_min <= f <= f_max (Hz); NaN if there is none. Only local maxima
    count, so a range edge is not returned just because the power is
    highest there. On a spectrum without a real peak (e.g. power falling
    with frequency) the result is a ripple of the estimate, usually near
    f_min: look at the spectrum."""
    f = np.asarray(f)
    psd = np.asarray(psd)
    peaks, _ = find_peaks(psd)
    peaks = peaks[(f[peaks] >= f_min) & (f[peaks] <= f_max)]
    if len(peaks) == 0:
        return np.nan
    return f[peaks[np.argmax(psd[peaks])]]
