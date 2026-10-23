# Returns the power spectral density of a signal (Welch or multitaper) and
# its dominant oscillation frequency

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
