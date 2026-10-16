# Returns the power spectral density of a signal

import numpy as np
from scipy.signal import welch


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
