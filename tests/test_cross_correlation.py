# Tests of measures/cross_correlation.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_cross_correlation.py

import numpy as np

from helpers import DT, fake_result, legend, modulated_poisson, on_grid, \
    panels, poisson, save, shared_spikes, spike_monitor, style
from measures.cross_correlation import cross_correlogram, \
    cross_correlogram_monitor, cross_correlogram_pair

rng = np.random.default_rng(0)
T = 100.0                   # s
BIN = 1e-3                  # s
MAX_LAG = 0.05              # s


# --- 1. Definition: spike pairs at each lag, per T and per bin ------------

x, y = poisson(5, 20.0, rng), poisson(8, 20.0, rng)
lags, R = cross_correlogram_pair(x, y, BIN, MAX_LAG, 0, 20.0)
K = len(lags) // 2
edges = (np.arange(-K, K + 2) - 0.5) * BIN
pairs = np.histogram(np.subtract.outer(y, x).ravel(), edges)[0]
assert np.allclose(R, pairs / (20.0 * BIN)) and lags[K] == 0

# lags exactly on a bin edge on the simulation grid are in the bin that
# starts there, with dt (whole steps) and without (rounding). 1 ms bins are
# 10 steps of DT, with edges at +-5, 15, ... steps: j fires d steps after
# i, at ~1000 places on the grid 1013 steps apart (farther than the lag
# range, so each spike of i sees only its own partner), and every pair
# must be in bin floor(d / 10 + 1/2)
starts = np.arange(20, round(T / DT) - 20, 1013)
for d in (-15, -6, -5, -4, 4, 5, 6, 15):
    x, y = starts * DT, (starts + d) * DT
    k = int(np.floor(d / 10 + 0.5))
    for dt in (None, DT):
        lags, R = cross_correlogram_pair(x, y, BIN, MAX_LAG, 0, T, dt=dt)
        counts = np.round(R * T * BIN).astype(int)
        assert counts[len(lags) // 2 + k] == len(starts) == counts.sum()

result = fake_result([on_grid(poisson(20, 2, rng)) for _ in range(5)],
                     [on_grid(poisson(20, 2, rng)) for _ in range(5)], 2.0)
lags_r, R_E, R_I = cross_correlogram(result, BIN, MAX_LAG, n_pairs=10)
assert R_E.shape == (10, len(lags_r))


# --- 2. Independent trains: flat at nu_i nu_j (1 - |tau|/T) ---------------

x, y = poisson(20, T, rng), poisson(30, T, rng)
lags, R_ind = cross_correlogram_pair(x, y, BIN, MAX_LAG, 0, T)
_, R_ind_norm = cross_correlogram_pair(x, y, BIN, MAX_LAG, 0, T,
                                       normalize=True)
print(f"independent: mean normalized R = {R_ind_norm.mean():.3f} (expected 1)")
assert abs(R_ind_norm.mean() - 1) < 0.02
assert np.allclose(R_ind_norm, R_ind / (x.size * y.size / T ** 2
                                        * (1 - np.abs(lags) / T)))


# --- 3. j fires 5 ms after i: peak at tau = +5 ms -------------------------

x = poisson(20, T, rng)
follow = x[rng.random(x.size) < 0.5]
y = np.sort(np.concatenate([follow + 0.005 + 0.001 * rng.standard_normal(
    follow.size), poisson(10, T, rng)]))
lags, R_delay = cross_correlogram_pair(x, y, BIN, MAX_LAG, 0, T,
                                       normalize=True)
assert np.isclose(lags[np.argmax(R_delay)], 0.005)


# --- 4. Common input: shared spikes give a peak at tau = 0 ----------------

cells = spike_monitor(shared_spikes(20, 20, 0.3, T, rng, jitter=1e-3))
lags, R_common = cross_correlogram_monitor(cells, BIN, MAX_LAG, 0, T,
                                           n_pairs=30, seed=1, normalize=True)
R_common = R_common.mean(axis=0)
assert lags[np.argmax(R_common)] == 0


# --- 5. A shared rhythm: rates nu (1 + m cos 2 pi f t), otherwise independent

# R / (nu_i nu_j) = 1 + m^2/2 cos(2 pi f tau): side peaks at +-1/f
m, f = 0.5, 40.0
cells = spike_monitor([on_grid(modulated_poisson(20, m, f, T, rng))
                       for _ in range(20)])
lags, R_rhythm = cross_correlogram_monitor(cells, BIN, MAX_LAG, 0, T,
                                           n_pairs=60, seed=1, normalize=True)
R_rhythm = R_rhythm.mean(axis=0)
theory = 1 + m ** 2 / 2 * np.cos(2 * np.pi * f * lags)
print(f"shared 40 Hz rhythm: max |R - theory| = "
      f"{np.abs(R_rhythm - theory).max():.3f}")
assert np.abs(R_rhythm - theory).max() < 0.1


# --- Figure ---------------------------------------------------------------

fig, ax = panels(4, width=1.7)
rows = [(R_ind_norm, 'independent', None),
        (R_delay, 'j fires 5 ms after i', None),
        (R_common, 'common input', None),
        (R_rhythm, '40 Hz rhythm', theory)]
for a, (R, title, curve) in zip(ax, rows):
    a.plot(lags * 1e3, R, color='k', lw=0.8, drawstyle='steps-mid',
           label='measured')
    if curve is not None:
        a.plot(lags * 1e3, curve, color='C3', lw=1,
               label=r'$1 + \frac{m^2}{2}\cos 2\pi f\tau$')
        legend(a)
    a.axhline(1, color='0.6', ls=':', lw=1)
    a.set_xlabel(r'$\tau$ (ms)')
    a.set_title(title)
ax[0].set_ylabel(r'$R_{ij}(\tau) / \nu_i \nu_j$')
style(ax)
save(fig, 'test_cross_correlation')
