# Returns the magnitude-squared coherence between two continuous signals

"""
Coherence - user guide
======================

Metric
    Magnitude-squared coherence of two continuous signals x(t), y(t):
        C_xy(f) = |S_xy(f)|^2 / (S_xx(f) S_yy(f))
    with S_xx, S_yy their power spectra and S_xy their cross-spectrum.
    Between 0 and 1: 1 = y is a linear function of x at frequency f (any
    amplitude ratio, any fixed phase lag), 0 = no linear relation at f.
    The angle of S_xy is the phase of y relative to x.

Functions
    coherence(x, y, dt, segment_length)
        (f, C) with Welch estimates of all spectra
    cross_spectrum(x, y, dt, segment_length)
        (f, S_xy), complex
    welch_segments(n_samples, dt, segment_length)
        samples per Welch segment (checks it fits the signal)

Example
    from measures.coherence import coherence
    f, C = coherence(L_area1, L_area2, dt=1e-4, segment_length=0.1)

Notes
    dt and segment_length in seconds, same Welch settings as PSD.psd. The
    spectra must be averaged over segments: with one segment C = 1 at all
    frequencies, and with K segments unrelated signals still give C ~ 1/K.
    Coherence is driven by both phase consistency and amplitude
    co-variation (compare with PLV.plv_signal_pair, which ignores
    amplitudes). A filtered copy of a signal (e.g. an LFP proxy built from
    a population rate, against that rate) is coherent with it by
    construction.
"""

import numpy as np
from scipy.signal import csd, welch


def welch_segments(n_samples, dt, segment_length):
    """Number of samples per Welch segment; checks it fits the signal."""
    n_per_segment = int(round(segment_length / dt))
    if n_per_segment > n_samples:
        raise ValueError("segment_length is longer than the signal")
    return n_per_segment


def cross_spectrum(x, y, dt, segment_length):
    """Cross-spectral density S_xy(f) of x and y (same length, sampled
    every dt seconds) by Welch's method, with segments of segment_length
    seconds. Returns (f, S_xy), f in Hz and S_xy complex, in
    (units of x)(units of y)/Hz; its angle is the phase of y relative to x.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same length")
    n = welch_segments(len(x), dt, segment_length)
    return csd(x, y, fs=1 / dt, nperseg=n)


def coherence(x, y, dt, segment_length):
    """Magnitude-squared coherence C_xy(f) = |S_xy|^2 / (S_xx S_yy) of x and
    y (same length, sampled every dt seconds), with all spectra estimated
    by Welch's method on segments of segment_length seconds (see the module
    tutorial for the bias). Returns (f, C), f in Hz and C in [0, 1] (NaN
    where a signal has no power).
    """
    f, S_xy = cross_spectrum(x, y, dt, segment_length)
    n = welch_segments(len(x), dt, segment_length)
    _, S_xx = welch(np.asarray(x, dtype=float), fs=1 / dt, nperseg=n)
    _, S_yy = welch(np.asarray(y, dtype=float), fs=1 / dt, nperseg=n)
    with np.errstate(divide='ignore', invalid='ignore'):
        C = np.abs(S_xy) ** 2 / (S_xx * S_yy)
    return f, C
