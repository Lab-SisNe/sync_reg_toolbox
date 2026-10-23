# Tests of measures/spectral_entropy.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_spectral_entropy.py

import numpy as np
from scipy import stats
from scipy.signal import lfilter

from helpers import COLORS, legend, panels, save, style
from measures.PSD import multitaper_psd
from measures.spectral_entropy import spectral_entropy

rng = np.random.default_rng(0)
DT = 1e-3                   # s
T = 20.0                    # s
n = int(T / DT)
t = np.arange(n) * DT


# --- 1. Definition: flat -> 1, single bin -> 0 ----------------------------

f = np.linspace(0, 100, 101)
assert np.isclose(spectral_entropy(f, np.ones(101)), 1)
assert np.isclose(spectral_entropy(f, np.eye(101)[30]), 0)
power = rng.random(101)
assert np.isclose(spectral_entropy(f, power), stats.entropy(power) / np.log(101))
# two equal bins out of N_f -> log 2 / log N_f; range limits select the bins
two = np.zeros(101); two[[10, 20]] = 1
assert np.isclose(spectral_entropy(f, two), np.log(2) / np.log(101))
assert np.isclose(spectral_entropy(f, two, f_min=5, f_max=25),
                  np.log(2) / np.log(21))


# --- 2. Signals: white noise ~ 1, a growing oscillation lowers H_S --------

def entropy_of(signal, f_max=200):
    f, S = multitaper_psd(signal, DT, 1.0)
    return spectral_entropy(f, S, f_min=1, f_max=f_max), f, S


H_white, f_white, S_white = entropy_of(rng.standard_normal(n))
H_ar, f_ar, S_ar = entropy_of(lfilter([1], [1, -0.95], rng.standard_normal(n)))
print(f"white noise H_S = {H_white:.3f}, AR(1) H_S = {H_ar:.3f}")
assert H_white > 0.99 and H_ar < H_white

amplitudes = np.array([0, 0.1, 0.2, 0.5, 1, 2, 5])
H_sine = [entropy_of(a * np.sin(2 * np.pi * 40 * t)
                     + rng.standard_normal(n))[0] for a in amplitudes]
print("40 Hz sine of amplitude", amplitudes, "in noise: H_S =",
      np.round(H_sine, 3))
assert np.all(np.diff(H_sine) < 0)
_, f_sine, S_sine = entropy_of(1 * np.sin(2 * np.pi * 40 * t)
                               + rng.standard_normal(n))


# --- Figure ---------------------------------------------------------------

fig, ax = panels(2)
for (f, S, label), color in zip(
        [(f_white, S_white, f'white noise ({H_white:.2f})'),
         (f_ar, S_ar, f'AR(1) ({H_ar:.2f})'),
         (f_sine, S_sine, f'40 Hz sine + noise ({H_sine[4]:.2f})')],
        (COLORS[0], COLORS[1], 'k')):
    keep = (f >= 1) & (f <= 200)
    ax[0].semilogy(f[keep], S[keep], color=color, lw=0.8, label=label)
ax[0].set_xlabel('f (Hz)')
ax[0].set_ylabel(r'$S_{yy}$')
ax[0].set_title(r'spectra ($H_S$)')
legend(ax[0])

ax[1].semilogx(amplitudes[1:], H_sine[1:], 'o-', color='k', markersize=3)
ax[1].axhline(H_sine[0], color='0.6', ls=':', lw=1, label='noise only')
ax[1].set_xlabel('sine amplitude / noise std')
ax[1].set_ylabel(r'$H_S$')
legend(ax[1])

style(ax)
save(fig, 'test_spectral_entropy')
