"""
Autocovariance and oscillation period - user guide
==================================================

Metric
    Temporal structure of a continuous signal y(t) (mean removed):
        C_yy(tau) = 1/T int_0^(T - tau) y(t) y(t + tau) dt
    C(0) is the variance. A rhythm shows up as a sequence of peaks: the lag
    of the first peak after tau = 0 is one cycle, and its height
    C(period) / C(0) says how strongly the signal repeats itself. The
    Fourier transform of C_yy is the periodogram (Wiener-Khinchin).

Computation
    By FFT: C is the inverse transform of |Y(f)|^2, with the signal
    zero-padded so that the products do not wrap around.

Functions
    autocovariance(signal, dt, max_lag, normalize=False)
        (lags, C) for 0 <= tau <= max_lag; normalize=True gives C / C(0)
    oscillation_period(lags, C, min_height=0.0)
        (period, height) of the first peak after the first zero crossing,
        (NaN, NaN) if there is none

Example
    from sync_reg_toolbox.measures.autocovariance import (
        autocovariance, oscillation_period)
    lags, C = autocovariance(rate, dt=1e-4, max_lag=0.1)
    period, height = oscillation_period(lags, C)

Notes
    dt, max_lag and the lags in seconds, C in (signal units)^2. Dividing by
    T (not T - tau) makes C decay as (1 - tau/T): keep max_lag << T. Noise
    gives small ripples after the zero crossing even without a rhythm:
    read the period together with its height, or set min_height.
"""

import numpy as np


def autocovariance(signal, dt, max_lag, normalize=False):
    """C_yy(tau) of a signal sampled every dt, for 0 <= tau <= max_lag (s),
    with y the signal minus its mean and T its duration; in samples,
    C(m dt) = 1/n sum_{k=0}^{n-1-m} y_k y_{k+m}. Dividing by T (not by the
    overlap T - tau) keeps the Fourier transform of C equal to the
    periodogram. C(-tau) = C(tau), so only tau >= 0 is returned.

    normalize : return C(tau) / C(0), the autocorrelation, in [-1, 1]

    Returns (lags, C), lags in seconds, C in (units of signal)^2.
    """
    y = np.asarray(signal, dtype=float)
    y = y - y.mean()
    n = len(y)
    n_lags = int(round(max_lag / dt))
    if not 0 <= n_lags < n:
        raise ValueError("max_lag must be shorter than the signal")
    n_fft = 2 ** int(np.ceil(np.log2(2 * n - 1)))   # no wrap-around
    Y = np.fft.rfft(y, n_fft)
    C = np.fft.irfft(np.abs(Y) ** 2, n_fft)[:n_lags + 1] / n
    if normalize:
        C = C / C[0]
    return np.arange(n_lags + 1) * dt, C


def oscillation_period(lags, C, min_height=0.0):
    """Duration of one cycle: the lag of the first peak of C after tau = 0,
    and its height C(period) / C(0), in [0, 1].

    The peak is the maximum of the first positive lobe of C after its first
    zero crossing; it must be higher than min_height C(0). This skips the
    decay of the peak at tau = 0 and the ripples noise adds on its flanks.
    Returns (NaN, NaN) if there is no such peak up to the largest lag (no
    oscillation, or max_lag shorter than one cycle). A signal without any
    oscillation still has positive ripples after the zero crossing, of a
    few percent for recordings of a few seconds, so a low height means no
    clear rhythm: check C for a sequence of peaks at multiples of the
    period, or set min_height.
    """
    lags = np.asarray(lags)
    C = np.asarray(C)
    below = np.flatnonzero(C <= 0)
    if len(below) == 0:
        return np.nan, np.nan
    # first positive lobe after the first zero crossing
    positive = np.flatnonzero(C[below[0]:] > 0)
    if len(positive) == 0:
        return np.nan, np.nan
    start = below[0] + positive[0]
    end = np.flatnonzero(C[start:] <= 0)
    end = start + end[0] if len(end) else len(C)
    k = start + np.argmax(C[start:end])
    # the maximum must be a peak, not the last lag of a lobe still rising
    if k == len(C) - 1 or C[k] <= max(min_height, 0) * C[0]:
        return np.nan, np.nan
    return lags[k], C[k] / C[0]
