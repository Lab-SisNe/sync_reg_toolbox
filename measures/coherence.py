# Returns the magnitude-squared coherence between two continuous signals

"""
Coherence - user tutorial
=========================

Magnitude-squared coherence between two signals x(t) and y(t):

    C_xy(f) = |S_xy(f)|^2 / (S_xx(f) S_yy(f)),

where S_xx and S_yy are the power spectral densities (autospectra) of x
and y, and S_xy is their cross-spectral density. C_xy(f) lies in [0, 1]:
1 when y is a linear function of x at frequency f (any amplitude ratio and
any fixed phase lag), 0 when they are linearly unrelated at f.

All spectra are estimated by Welch's method with the same settings as
measures.PSD.psd: segments of segment_length seconds overlapping by 50%,
mean removed and Hann window applied in each segment, and averaged over
segments. The averaging is essential: with a single segment C_xy(f) = 1 at
every frequency. With K independent segments, two unrelated signals give
C_xy(f) of about 1/K (bias), so shorter segments lower this floor but
coarsen the frequency resolution 1/segment_length.


Usage
-----
    import numpy as np
    from measures.coherence import coherence, cross_spectrum

    dt = 1e-3                                  # s (1 kHz sampling)
    t = np.arange(0, 20, dt)
    rng = np.random.default_rng(0)
    x = np.sin(2 * np.pi * 40 * t) + rng.standard_normal(t.size)
    y = np.sin(2 * np.pi * 40 * t + 1.0) + rng.standard_normal(t.size)

    f, C = coherence(x, y, dt, segment_length=0.5)
    print(C[np.argmin(abs(f - 40))])           # close to 1 at 40 Hz
    print(np.median(C))                        # ~1/K elsewhere

    f, S_xy = cross_spectrum(x, y, dt, segment_length=0.5)
    print(np.angle(S_xy[np.argmin(abs(f - 40))]))   # phase lag at 40 Hz

Proxy LFP vs population rate of the Brunel network:

    from brian2 import Hz
    from network.run_brunel import run_brunel
    from measures.LFP import phenomenological_lfp

    result = run_brunel()
    L, S_E, S_I, dt = phenomenological_lfp(result)
    rate_E = np.asarray(result['rateE'].rate / Hz)
    k0 = int(0.2 / dt)                         # drop the transient
    f, C = coherence(L[k0:], rate_E[k0:], dt, segment_length=0.1)

Here C is close to 1 at all frequencies by construction: L is a linear
filter of the E and I rates, and a filtered copy of a signal is fully
coherent with it. To measure coordination, compare signals that do not
share their spikes, e.g. proxies of two disjoint groups of neurons
(see tests/test_coherence.py).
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
