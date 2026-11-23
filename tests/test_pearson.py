# Tests of measures/pearson.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_pearson.py

import numpy as np
from scipy import integrate, stats

from helpers import DT, fake_result, legend, panels, poisson, save, \
    shared_spikes, spike_monitor, style
from measures.pearson import binned_counts, pearson, pearson_monitor, \
    pearson_pair

rng = np.random.default_rng(0)
T = 50.0                    # s
RATE = 20.0                 # Hz


# --- 1. Definition --------------------------------------------------------

counts = binned_counts(np.array([0.01, 0.02, 0.15, 0.31]), 0.1, 0, 3)
assert list(counts) == [2, 1, 0]                 # 0.31 is in an incomplete bin
# [0, 0.3) holds 3 whole bins of 0.1 s, although 0.3 / 0.1 is
# 2.9999999999999996 in floats. A: bins 0 and 2, B: bins 1 and 2, so
# rho = -1/2 (with the last bin dropped it would be -1)
two_cells = spike_monitor([np.array([0.05, 0.25]), np.array([0.15, 0.25])])
assert np.allclose(pearson_monitor(two_cells, 0.1, 0.0, 0.3, n_pairs=4), -0.5)
# spikes on the simulation grid, one every 7 steps, so many lie exactly on
# a 5 ms bin edge (every 50 steps): with dt (whole steps) and without
# (margin) each is in the bin that starts there
ts = np.arange(0, 20000, 7) * DT
for dt in (None, DT):
    counts = binned_counts(ts, 5e-3, 0.0, 400, dt)
    assert list(counts[:3]) == [8, 7, 7]    # steps 0-49, 56-98, 105-147
assert np.array_equal(binned_counts(ts, 5e-3, 0.0, 400, DT),
                      binned_counts(ts, 5e-3, 0.0, 400))
x, y = rng.poisson(3, 500), rng.poisson(3, 500)
assert np.isclose(pearson_pair(x, y), np.corrcoef(x, y)[0, 1])
assert np.isclose(pearson_pair(x, x), 1)
assert np.isnan(pearson_pair(x, np.full(500, 2)))   # constant counts

result = fake_result([poisson(RATE, 2, rng) for _ in range(5)],
                     [poisson(RATE, 2, rng) for _ in range(5)], t_end=2.0)
rho_E, rho_I = pearson(result, bin_size=0.01, n_pairs=10)
assert rho_E.shape == (10,) and np.all(np.abs(rho_E) <= 1)


# --- 2. Cells sharing a fraction c of their spikes: rho = c ---------------

# shared Poisson counts s plus independent counts e_i: Cov = Var(s) = c nu
# Delta and Var(n_i) = nu Delta, so rho = c for any bin width
C = [0.0, 0.1, 0.3, 0.5, 0.8, 1.0]
rho_c = []
for c in C:
    cells = spike_monitor(shared_spikes(40, RATE, c, T, rng))
    rho_c.append(np.nanmean(pearson_monitor(cells, 5e-3, 0, T, n_pairs=100,
                                            seed=1)))
    print(f"c = {c:.1f}: mean rho = {rho_c[-1]:.3f}")
    assert abs(rho_c[-1] - c) < 0.03


# --- 3. Shared spikes jittered by sigma: rho grows with the bin width -----

# a shared spike counts in both cells only if both jittered copies fall in
# the same bin: rho = c E[(1 - |d| / Delta)+], with d ~ N(0, 2 sigma^2)
c, sigma = 0.5, 5e-3
bins = np.array([1, 2, 5, 10, 20, 50, 100]) * 1e-3
cells = spike_monitor(shared_spikes(40, RATE, c, T, rng, jitter=sigma))
rho_bin = [np.nanmean(pearson_monitor(cells, b, 0, T, n_pairs=100, seed=1))
           for b in bins]


def rho_jitter(b):
    d = stats.norm(scale=np.sqrt(2) * sigma)
    return c * integrate.quad(lambda u: (1 - abs(u) / b) * d.pdf(u), -b, b)[0]


for b, r in zip(bins, rho_bin):
    print(f"bin {b * 1e3:5.0f} ms: rho = {r:.3f} (theory {rho_jitter(b):.3f})")
    assert abs(r - rho_jitter(b)) < 0.04


# --- Figure ---------------------------------------------------------------

fig, ax = panels(2)
ax[0].plot([0, 1], [0, 1], color='C3', lw=1, label=r'theory $\rho = c$')
ax[0].plot(C, rho_c, 'o', color='k', markersize=3, label='measured')
ax[0].set_xlabel('shared fraction c')
ax[0].set_ylabel(r'$\overline{\rho}$')
legend(ax[0])

b_line = np.logspace(-3, -1, 60)
ax[1].semilogx(b_line * 1e3, [rho_jitter(b) for b in b_line], color='C3',
               lw=1, label='theory')
ax[1].semilogx(bins * 1e3, rho_bin, 'o', color='k', markersize=3,
               label=f'c = {c}, jitter {sigma * 1e3:g} ms')
ax[1].set_xlabel(r'bin width $\Delta$ (ms)')
ax[1].set_ylabel(r'$\overline{\rho}$')
ax[1].set_ylim(0, 0.6)
legend(ax[1])

style(ax)
save(fig, 'test_pearson')
