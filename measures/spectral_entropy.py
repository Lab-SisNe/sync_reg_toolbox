# Returns the normalized spectral entropy of a power spectral density

"""
Spectral entropy - user guide
=============================

Metric
    Normalized Shannon entropy of a power spectrum over N_f frequency bins,
        p_k = S(f_k) / sum_j S(f_j),    H_S = -sum_k p_k log p_k / log N_f
    between 0 and 1: 1 = flat spectrum (broadband, e.g. asynchronous
    activity), close to 0 = power concentrated in a narrow peak (rhythmic,
    synchronous activity).

Functions
    spectral_entropy(f, psd, f_min=None, f_max=None)
        H_S of a spectrum (e.g. from PSD.psd), restricted to
        f_min <= f <= f_max

Example
    from measures.PSD import psd
    from measures.spectral_entropy import spectral_entropy
    f, S = psd(rate, dt=1e-4, segment_length=0.4)
    H = spectral_entropy(f, S, f_min=1, f_max=500)

Notes
    H_S depends on the frequency range and on the estimator (its
    resolution and variance: a noisy estimate of a flat spectrum gives
    H_S slightly below 1): report both.
"""

import numpy as np


def spectral_entropy(f, psd, f_min=None, f_max=None):
    """Normalized spectral entropy H_S (eqs. 1.31-1.32) of a PSD.

    f, psd       : frequencies and power, e.g. as returned by PSD.psd
    f_min, f_max : keep only the bins with f_min <= f <= f_max (Hz);
                   None means no bound on that side

    The selected N_f bins are normalized to p_k = S(f_k) / sum_j S(f_j)
    and H_S = -sum_k p_k log(p_k) / log(N_f), with 0 log 0 = 0. H_S is 1
    for a flat spectrum and 0 when all power sits in a single bin.
    Returns NaN if the selected bins have zero total power.
    """
    f = np.asarray(f)
    psd = np.asarray(psd)
    keep = np.ones(len(f), dtype=bool)
    if f_min is not None:
        keep &= f >= f_min
    if f_max is not None:
        keep &= f <= f_max
    s = psd[keep]

    n_f = len(s)
    if n_f < 2:
        raise ValueError("need at least 2 frequency bins in the selected range")
    total = s.sum()
    if total <= 0:
        return np.nan

    p = s / total
    p = p[p > 0]                          # 0 log 0 = 0
    return -np.sum(p * np.log(p)) / np.log(n_f)
