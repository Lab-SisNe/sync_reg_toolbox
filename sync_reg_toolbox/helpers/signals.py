"""
Signal processing shared by several measures
============================================

Functions
    gaussian_kernel(h, dt)
        K_h(u) = exp(-u^2 / (2 h^2)) / (sqrt(2 pi) h) sampled every dt
    analytic_signal(x, dt, freq_band=None, order=4)
        z(t) = x(t) + i H[x(t)] after a zero-phase band-pass
    welch_segment(n_samples, dt, segment_length)
        samples per Welch segment

Notes
    Times in seconds, frequencies in Hz.
"""

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt


def gaussian_kernel(h, dt):
    """K_h(u) = exp(-u^2 / (2 h^2)) / (sqrt(2 pi) h), the normal density of
    standard deviation h (unit area), sampled at u = k dt and cut at
    |u| <= 4h: an array of odd length 2 half + 1, centred on u = 0."""
    half = int(np.ceil(4 * h / dt))
    u = np.arange(-half, half + 1) * dt
    return np.exp(-u**2 / (2 * h**2)) / (np.sqrt(2 * np.pi) * h)


def analytic_signal(x, dt, freq_band=None, order=4):
    """Analytic signal z(t) = x(t) + i H[x(t)] = A(t) exp(i phi(t)) of x
    (last axis = time, sampled every dt). x is first band-passed in
    freq_band (Hz) by a zero-phase Butterworth filter; with freq_band=None
    only its mean is removed (a constant offset would pin the phase near 0).
    """
    x = np.asarray(x, dtype=float)
    if freq_band is None:
        return hilbert(x - x.mean(axis=-1, keepdims=True))
    nyq = 0.5 * (1 / dt)
    low, high = freq_band
    if not 0 < low < high < nyq:
        raise ValueError(f"freq_band must satisfy 0 < low < high < {nyq} Hz")
    sos = butter(order, [low / nyq, high / nyq], btype='band', output='sos')
    return hilbert(sosfiltfilt(sos, x))


def welch_segment(n_samples, dt, segment_length):
    """Number of samples in a Welch segment of segment_length seconds;
    ValueError if it is longer than the signal."""
    n_per_segment = int(round(segment_length / dt))
    if n_per_segment > n_samples:
        raise ValueError("segment_length is longer than the signal")
    return n_per_segment
