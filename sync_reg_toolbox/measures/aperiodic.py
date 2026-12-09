"""
Aperiodic (1/f) exponent and spectral prominence - user guide
=============================================================

Metric
    Exponent alpha of the aperiodic background of the PSD of a continuous
    signal y(t), S_yy(f) ~ 1/f^alpha: how fast power
    falls with frequency once the oscillatory peaks are set apart. Larger
    alpha = steeper decay. Two fits over a range of frequencies:
    - spectral parameterization (Donoghue et al. 2020), knee mode, fitted
      with the specparam package (formerly FOOOF):
          log10 S(f) = b - log10(k + f^alpha) + Gaussian peaks,
      which separates up to MAX_N_PEAKS oscillatory peaks from the
      aperiodic background, with a bend (knee k) at low frequencies;
    - log-log: minus the slope of a straight line fitted to log S against
      log f, peaks and knee included.
    Spectral prominence of the dominant peak, for the collective
    oscillation (PSD of the population rate r(t), mean removed):
        O = P(f_peak) / P_bkg(f_peak),
    P(f_peak) the PSD at the dominant peak, P_bkg the aperiodic background
    fitted as above, at the same frequency.

Functions
    loglog_fit(f, psd, f_min, f_max)
        (c, alpha) of the line log S = c - alpha log f fitted over
        f_min <= f <= f_max
    aperiodic_background(f, psd, f_min, f_max, method)
        (alpha, P_bkg) of the aperiodic fit over [f_min, f_max]: its
        exponent and a function giving the background power at any f
    aperiodic_fit(f, psd, f_min, f_max, method='specparam')
        alpha of a given PSD, fitted over f_min <= f <= f_max
    aperiodic_exponent(signal, dt, segment_length=None, f_min=1.0,
                       f_max=200.0, method='specparam')
        alpha of a signal sampled every dt, from its Welch PSD (measures/PSD)
    spectral_prominence(f, psd, f_min=5.0, f_max=1000.0,
                        method='specparam', f_peak=None)
        (f_peak, O) of the dominant peak in [f_min, f_max]

Example
    from sync_reg_toolbox.measures.aperiodic import (
        aperiodic_exponent, aperiodic_fit, spectral_prominence)
    from sync_reg_toolbox.measures.PSD import multitaper_psd
    alpha = aperiodic_exponent(lfp, dt=1e-4)                 # whole signal
    alpha = aperiodic_exponent(lfp, dt=1e-4, segment_length=0.5)
    alpha = aperiodic_fit(*multitaper_psd(lfp, 1e-4, 2.0), 1, 200)
    f_peak, O = spectral_prominence(*network_psd(data))      # settings
"""

import warnings

import numpy as np

from sync_reg_toolbox.measures.PSD import peak_frequency, psd as welch_psd

MAX_N_PEAKS = 6     # oscillatory peaks the specparam model may fit
MIN_POINTS = 5      # frequencies needed for the log-log fit


def loglog_fit(f, psd, f_min, f_max):
    """(c, alpha) of the line log S = c - alpha log f fitted over
    f_min <= f <= f_max; NaN if fewer than MIN_POINTS frequencies with
    S > 0 lie there."""
    keep = (f >= f_min) & (f <= f_max) & (psd > 0)
    if keep.sum() < MIN_POINTS:
        return np.nan, np.nan
    slope, c = np.polyfit(np.log(f[keep]), np.log(psd[keep]), 1)
    return float(c), float(-slope)


def aperiodic_background(f, psd, f_min, f_max, method):
    """The aperiodic fit of the spectrum over f_min <= f <= f_max, as
    (alpha, P_bkg): its exponent and a function giving the background
    power at any frequency. specparam in knee mode (method='specparam'; the
    log-log line, with a warning, if specparam is missing or fails) or the
    log-log line (method='loglog')."""
    f = np.asarray(f, dtype=float)
    psd = np.asarray(psd, dtype=float)
    if not 0 < f_min < f_max:
        raise ValueError("need 0 < f_min < f_max")
    if method not in ('specparam', 'loglog'):
        raise ValueError("method must be 'specparam' or 'loglog'")
    if method == 'specparam':
        try:
            from specparam import SpectralModel
        except ImportError:
            warnings.warn("specparam is not installed: log-log fit used "
                          "instead")
        else:
            # debug=True: a failed fit raises an error instead of leaving
            # the model empty
            model = SpectralModel(aperiodic_mode='knee',
                                  max_n_peaks=MAX_N_PEAKS, verbose=False,
                                  debug=True)
            try:
                model.fit(f, psd, [f_min, f_max])
            except Exception as error:      # specparam raises several types
                warnings.warn(f"specparam fit failed ({error}): log-log fit "
                              "used instead")
            else:
                offset, knee, alpha = model.get_params('aperiodic')

                def p_bkg(x):     # log10 P = offset - log10(knee + f^alpha)
                    with np.errstate(invalid='ignore', divide='ignore'):
                        return 10 ** (offset - np.log10(knee + x**alpha))
                return float(alpha), p_bkg
    c, alpha = loglog_fit(f, psd, f_min, f_max)
    return alpha, lambda x: np.exp(c) * x**(-alpha)


def aperiodic_fit(f, psd, f_min, f_max, method='specparam'):
    """alpha of the spectrum psd at the frequencies f, fitted over
    f_min <= f <= f_max (Hz): specparam in knee mode (method='specparam';
    the log-log slope, with a warning, if specparam is missing or fails) or
    the log-log slope (method='loglog')."""
    return aperiodic_background(f, psd, f_min, f_max, method)[0]


def aperiodic_exponent(signal, dt, segment_length=None, f_min=1.0,
                       f_max=200.0, method='specparam'):
    """alpha of a signal sampled every dt, from its PSD by measures.PSD.psd
    (segments of segment_length seconds; None = the whole signal), fitted
    over f_min <= f <= f_max (Hz) by aperiodic_fit."""
    signal = np.asarray(signal, dtype=float)
    if f_max > 0.5 / dt:
        raise ValueError(f"f_max must be at most the Nyquist frequency "
                         f"{0.5 / dt:g} Hz")
    if segment_length is None:
        segment_length = len(signal) * dt
    f, S = welch_psd(signal, dt, segment_length)
    return aperiodic_fit(f, S, f_min, f_max, method)


def spectral_prominence(f, psd, f_min=5.0, f_max=1000.0,
                        method='specparam', f_peak=None):
    """(f_peak, O) of the spectrum psd at the frequencies f (e.g. of the
    population rate, mean removed): f_peak the dominant peak in
    [f_min, f_max] (Hz; by default the largest local maximum,
    measures.PSD.peak_frequency), O = P(f_peak) / P_bkg(f_peak) with P_bkg
    the aperiodic background fitted over [f_min, f_max] (see aperiodic_fit).
    O is NaN if there is no peak or no background."""
    f = np.asarray(f, dtype=float)
    psd = np.asarray(psd, dtype=float)
    if f_peak is None:
        f_peak = peak_frequency(f, psd, f_min, f_max)
    if np.isnan(f_peak):
        return f_peak, np.nan
    _, p_bkg = aperiodic_background(f, psd, f_min, f_max, method)
    peak = psd[np.argmin(np.abs(f - f_peak))]      # P at the bin of f_peak
    background = p_bkg(f_peak)
    if not background > 0:                         # NaN or a bad fit
        return f_peak, np.nan
    return f_peak, float(peak / background)
