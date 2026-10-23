# Simple examples of measures/autocovariance.py with known answers, and a
# figure of each autocovariance with the oscillation period read from it.
#
# Run from the repository root:
#   python tests/test_autocovariance.py

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import Hz, second
from scipy.signal import periodogram

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from measures.autocovariance import autocovariance, oscillation_period
from measures.PSD import peak_frequency, psd

RUN_NETWORK = True          # set to False to skip the Brunel simulations

DT = 1e-3                   # s, sampling step of the example signals
T = 20.0                    # s, duration
t = np.arange(0, T, DT)
rng = np.random.default_rng(0)


# --- 1. Definition: C(0) = variance, Fourier transform = periodogram ------

y = rng.standard_normal(2000) + 3
n = len(y)
lags, C = autocovariance(y, DT, max_lag=(n - 1) * DT)
assert np.isclose(C[0], np.var(y))

# Wiener-Khinchin: sum_tau C(tau) exp(-i 2 pi f tau) dt is the periodogram
c = np.concatenate([C[:0:-1], C])                   # lags -(n-1) .. n-1
m = np.arange(-(n - 1), n)
f, P = periodogram(y, fs=1 / DT)                    # one-sided, mean removed
S = np.array([DT * np.real(np.sum(c * np.exp(-2j * np.pi * fk * m * DT)))
              for fk in f])
S[(f > 0) & (f < 0.5 / DT)] *= 2                    # one-sided
print(f"Wiener-Khinchin: max rel. difference {np.abs(S - P).max() / P.max():.1e}")
assert np.allclose(S, P, atol=1e-10 * P.max())


# --- 2. Oscillation: C = A^2/2 cos(2 pi f tau), period 1/f ----------------

sine = np.sin(2 * np.pi * 40 * t) + 0.5 * rng.standard_normal(t.size)
lags_sine, C_sine = autocovariance(sine, DT, max_lag=0.1)
theory_sine = 0.5 * np.cos(2 * np.pi * 40 * lags_sine) * (1 - lags_sine / T)
period_sine, height_sine = oscillation_period(lags_sine, C_sine)
print(f"40 Hz sine + noise: period {period_sine * 1e3:.1f} ms "
      f"(expected 25.0), height {height_sine:.2f}")
assert np.abs(C_sine[1:] - theory_sine[1:]).max() < 0.02
assert np.isclose(period_sine, 0.025)


# --- 3. No oscillation: Ornstein-Uhlenbeck, C = exp(-tau / theta) ---------

theta = 0.01                                        # s, correlation time
a = np.exp(-DT / theta)
ou = np.zeros(t.size)
kicks = rng.standard_normal(t.size) * np.sqrt(1 - a ** 2)
for k in range(1, t.size):
    ou[k] = a * ou[k - 1] + kicks[k]
lags_ou, C_ou = autocovariance(ou, DT, max_lag=0.1)
period_ou, height_ou = oscillation_period(lags_ou, C_ou)
print(f"Ornstein-Uhlenbeck: C(theta)/C(0) = {C_ou[10] / C_ou[0]:.2f} "
      f"(expected {np.exp(-1):.2f}); ripple 'period' {period_ou * 1e3:.0f} ms "
      f"with height only {height_ou:.3f}")
assert abs(C_ou[10] / C_ou[0] - np.exp(-1)) < 0.05
assert np.isnan(period_ou) or height_ou < 0.1


# --- 4. Brunel network: E population rate in each regime ------------------

if RUN_NETWORK:
    from network.run_brunel import REGIMES, run_brunel

    network = {}
    for name in REGIMES:
        result = run_brunel(**REGIMES[name])
        rate = np.asarray(result['rateE'].rate / Hz)
        dt = float(result['rateE'].clock.dt / second)
        rate = rate[int(0.2 / dt):]                       # drop the transient
        lags_net, C_net = autocovariance(rate, dt, max_lag=0.1)
        period, height = oscillation_period(lags_net, C_net)
        f_net, S_net = psd(rate, dt, segment_length=0.4)
        f_peak = peak_frequency(f_net, S_net, 1, 0.5 / dt)   # up to Nyquist
        network[name] = (lags_net, C_net, period, height)
        print(f"{name:8s} period {period * 1e3:5.1f} ms (height {height:.2f})"
              f"   1/f_peak {1e3 / f_peak:5.1f} ms")


# --- Figure ---------------------------------------------------------------

def plot_autocovariance(ax, lags, C, title, theory=None):
    ax.axhline(0, color='0.8', lw=0.8)
    ax.plot(lags * 1e3, C / C[0], color='k', label='C(τ) / C(0)')
    if theory is not None:
        ax.plot(lags * 1e3, theory / C[0], color='tab:blue', ls='--',
                label='theory')
    period, height = oscillation_period(lags, C)
    if np.isfinite(period):
        ax.axvline(period * 1e3, color='tab:red', ls='--',
                   label=f'period {period * 1e3:.1f} ms (height {height:.2f})')
    ax.set_title(title, loc='left')
    ax.set_xlabel('lag τ (ms)')
    ax.legend(fontsize=8)


rows = [(lags_sine, C_sine, '40 Hz sine + noise', theory_sine),
        (lags_ou, C_ou, 'Ornstein–Uhlenbeck (no oscillation)',
         np.exp(-lags_ou / theta) * C_ou[0])]
if RUN_NETWORK:
    rows += [(lags_net, C_net, f'Brunel {name}, E rate', None)
             for name, (lags_net, C_net, _, _) in network.items()]
n_rows = int(np.ceil(len(rows) / 2))
fig, axes = plt.subplots(n_rows, 2, figsize=(11, 3 * n_rows), squeeze=False)
for ax, row in zip(axes.flat, rows):
    plot_autocovariance(ax, *row)
for ax in axes.flat[len(rows):]:
    ax.set_visible(False)

fig.tight_layout()
out = os.path.join(ROOT, 'tests', 'output', 'autocovariance_tests.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150)
print(f"all checks passed, figure saved to {out}")
