# Tests of measures/PSD.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_PSD.py

import numpy as np
from scipy.signal import lfilter

from helpers import COLORS, legend, panels, save, style
from measures.PSD import multitaper_psd, peak_frequency, psd

rng = np.random.default_rng(0)
DT = 1e-3                   # s, sampling step
T = 20.0                    # s
n = int(T / DT)


# --- 1. White noise: flat at 2 sigma^2 dt, integral = variance ------------

noise = 2 * rng.standard_normal(n) + 5          # variance 4, mean removed
for f, S in (psd(noise, DT, 1.0), multitaper_psd(noise, DT, 1.0)):
    assert abs(S[1:-1].mean() / (2 * 4 * DT) - 1) < 0.02
    assert abs(S.sum() * (f[1] - f[0]) / noise.var() - 1) < 0.02


# --- 2. AR(1) process: S(f) = 2 s^2 dt / (1 - 2a cos(2 pi f dt) + a^2) -----

a = 0.95
ar = lfilter([1], [1, -a], rng.standard_normal(n))
f_w, S_w = psd(ar, DT, 1.0)
f_m, S_m = multitaper_psd(ar, DT, 2.0)
theory = lambda f: 2 * DT / (1 - 2 * a * np.cos(2 * np.pi * f * DT) + a ** 2)
for f, S, name in ((f_w, S_w, 'Welch'), (f_m, S_m, 'multitaper')):
    ratio = S[1:-1] / theory(f[1:-1])
    print(f"AR(1), {name:10s}: mean S / theory = {ratio.mean():.3f}")
    assert abs(ratio.mean() - 1) < 0.05


# --- 3. Oscillation in noise: f_peak --------------------------------------

t = np.arange(n) * DT
sine = np.sin(2 * np.pi * 37.3 * t) + 2 * rng.standard_normal(n)
f_s, S_s = multitaper_psd(sine, DT, 0.5)
f_peak = peak_frequency(f_s, S_s, 10, 100)
print(f"37.3 Hz oscillation: f_peak = {f_peak:.2f} Hz (resolution +-0.5 Hz)")
assert abs(f_peak - 37.3) <= 0.5
# a spectrum that only decreases has no peak: NaN, not the edge of the range
f_line = np.linspace(0, 100, 201)
assert np.isnan(peak_frequency(f_line, 1 / (1 + f_line), 10, 90))


# --- 4. Multitaper: averaging K tapers divides the scatter by sqrt(K) -----

W = np.array([0.1, 0.2, 0.5, 1, 2, 5])            # Hz: K = 2TW - 1 tapers
K = (2 * T * W - 1).astype(int)
scatter = []
for w in W:
    f, S = multitaper_psd(noise, DT, w)
    scatter.append(S[1:-1].std() / S[1:-1].mean())
print("relative scatter x sqrt(K):", np.round(np.array(scatter) * np.sqrt(K), 2))
assert np.allclose(np.array(scatter) * np.sqrt(K), 1, atol=0.15)


# --- Figure ---------------------------------------------------------------

fig, ax = panels(3)
ax[0].loglog(f_w[1:], S_w[1:], color=COLORS[0], lw=0.8, label='Welch, 1 s')
ax[0].loglog(f_m[1:], S_m[1:], color='k', lw=0.8, label='multitaper, W = 2 Hz')
ax[0].loglog(f_w[1:], theory(f_w[1:]), color='C3', lw=1, label='theory')
ax[0].set_xlabel('f (Hz)')
ax[0].set_ylabel(r'$S_{yy}$ (1/Hz)')
ax[0].set_title('AR(1) process')
legend(ax[0])

keep = f_s < 100
ax[1].plot(f_s[keep], S_s[keep], color='k', lw=0.8)
ax[1].axvline(f_peak, color='C3', ls='--', lw=1,
              label=rf'$f_{{peak}}$ = {f_peak:.1f} Hz')
ax[1].set_xlabel('f (Hz)')
ax[1].set_ylabel(r'$S_{yy}$')
ax[1].set_title('37.3 Hz sine + noise')
legend(ax[1])

ax[2].loglog(K, 1 / np.sqrt(K), color='C3', lw=1, label=r'$1/\sqrt{K}$')
ax[2].loglog(K, scatter, 'o', color='k', markersize=3, label='white noise')
ax[2].set_xlabel('number of tapers K')
ax[2].set_ylabel('relative scatter of S')
legend(ax[2])

style(ax)
save(fig, 'test_PSD')
