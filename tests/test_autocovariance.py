# Tests of measures/autocovariance.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_autocovariance.py

import numpy as np
from scipy.signal import lfilter, periodogram

from helpers import legend, panels, save, style
from measures.autocovariance import autocovariance, oscillation_period

rng = np.random.default_rng(0)
DT = 1e-3                   # s
T = 20.0                    # s
n = int(T / DT)
t = np.arange(n) * DT


# --- 1. Definition: C(0) = variance, direct sum, Wiener-Khinchin ----------

y = rng.standard_normal(2000) + 3
lags, C = autocovariance(y, DT, max_lag=(len(y) - 1) * DT)
yc = y - y.mean()
direct = [np.sum(yc[:len(y) - m] * yc[m:]) / len(y) for m in range(50)]
assert np.isclose(C[0], y.var()) and np.allclose(C[:50], direct)
# the Fourier transform of C (all lags) is the periodogram
c = np.concatenate([C[:0:-1], C])
m = np.arange(-(len(y) - 1), len(y))
f, P = periodogram(y, fs=1 / DT)
S = np.array([DT * np.real(np.sum(c * np.exp(-2j * np.pi * fk * m * DT)))
              for fk in f])
S[(f > 0) & (f < 0.5 / DT)] *= 2                    # one-sided
assert np.allclose(S, P, atol=1e-10 * P.max())
# white noise: no correlation at tau > 0
lags_w, C_w = autocovariance(rng.standard_normal(n), DT, 0.05, normalize=True)
assert np.isclose(C_w[0], 1) and np.abs(C_w[1:]).max() < 0.03


# --- 2. Oscillation: C = A^2/2 cos(2 pi f tau), period 1/f -----------------

sine = np.sin(2 * np.pi * 40 * t) + 0.5 * rng.standard_normal(n)
lags, C_sine = autocovariance(sine, DT, max_lag=0.1)
theory_sine = 0.5 * np.cos(2 * np.pi * 40 * lags) * (1 - lags / T)
period, height = oscillation_period(lags, C_sine)
print(f"40 Hz sine: period {period * 1e3:.1f} ms (expected 25), height "
      f"{height:.2f} (expected 0.5 / 0.75 = 0.67)")
assert np.abs(C_sine[1:] - theory_sine[1:]).max() < 0.02
assert np.isclose(period, 0.025) and abs(height - 0.5 / 0.75) < 0.02


# --- 3. No oscillation: AR(1) / Ornstein-Uhlenbeck, C = exp(-tau/theta) ---

theta = 0.01
a = np.exp(-DT / theta)
ou = lfilter([1], [1, -a], rng.standard_normal(n))
lags, C_ou = autocovariance(ou, DT, max_lag=0.1, normalize=True)
assert np.abs(C_ou[:30] - np.exp(-lags[:30] / theta)).max() < 0.05
period_ou, height_ou = oscillation_period(lags, C_ou)
assert np.isnan(period_ou) or height_ou < 0.1        # only a small ripple


# --- 4. Damped oscillation: AR(2), rho(m) = r^m sin(m w + phi) / sin(phi) -

r, w = 0.99, 2 * np.pi * 20 * DT                     # 20 Hz, damped
ar2 = lfilter([1], [1, -2 * r * np.cos(w), r ** 2], rng.standard_normal(n))
lags, C_ar2 = autocovariance(ar2, DT, max_lag=0.2, normalize=True)
phi = np.arctan((1 + r ** 2) / (1 - r ** 2) * np.tan(w))
k = np.arange(len(lags))
theory_ar2 = r ** k * np.sin(k * w + phi) / np.sin(phi)
period_ar2, _ = oscillation_period(lags, C_ar2)
period_theory, _ = oscillation_period(lags, theory_ar2)
print(f"AR(2): period {period_ar2 * 1e3:.0f} ms (theory "
      f"{period_theory * 1e3:.0f} ms)")
assert np.abs(C_ar2 - theory_ar2).max() < 0.1
assert abs(period_ar2 - period_theory) <= 2e-3


# --- Figure ---------------------------------------------------------------

fig, ax = panels(3)
tau = np.arange(len(C_sine)) * DT
rows = [(tau, C_sine / C_sine[0], theory_sine / C_sine[0],
         '40 Hz sine + noise'),
        (tau, C_ou, np.exp(-tau / theta), 'AR(1), no oscillation'),
        (lags, C_ar2, theory_ar2, 'AR(2), damped 20 Hz')]
for a, (x, C, curve, title) in zip(ax, rows):
    a.axhline(0, color='0.8', lw=0.8)
    a.plot(x * 1e3, curve, color='C3', lw=1.5, label='theory')
    a.plot(x * 1e3, C, color='k', lw=0.8, label='measured')
    period, height = oscillation_period(x, C)
    if np.isfinite(period) and height > 0.1:
        a.axvline(period * 1e3, color='C0', ls='--', lw=1)
    a.set_xlabel(r'$\tau$ (ms)')
    a.set_title(title)
ax[0].set_ylabel(r'$C_{yy}(\tau) / C_{yy}(0)$')
legend(ax[0])
style(ax)
save(fig, 'test_autocovariance')
