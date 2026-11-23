# Tests of measures/pop_rate.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_pop_rate.py

import numpy as np

from helpers import COLORS, DT, fake_result, legend, modulated_poisson, \
    on_grid, panels, poisson, raster, save, spike_monitor, style
from measures.pop_rate import binned_rate, binned_rate_monitor

rng = np.random.default_rng(0)
N = 100                     # cells
RATE = 20.0                 # Hz


# --- 1. Definition: spikes per bin / (N * bin width) ----------------------

monitor = spike_monitor([np.array([0.001, 0.0015, 0.012]), np.array([0.0105])])
t_m, r = binned_rate_monitor(monitor, 2, 0.01, 0, 0.025)   # 2 full bins
assert np.allclose(t_m, [0, 0.01])
assert np.allclose(r, [2 / (2 * 0.01), 2 / (2 * 0.01)])
# [0, 0.3) holds 3 whole bins of 0.1 s, although 0.3 / 0.1 is
# 2.9999999999999996 in floats
t_m, r = binned_rate_monitor(monitor, 2, 0.1, 0, 0.3)
assert len(t_m) == 3
# spikes on the simulation grid, one every 7 steps, so many lie exactly on
# a 5 ms bin edge: with dt (whole steps) and without (rounding) each is in
# the bin that starts there
grid = spike_monitor([np.arange(0, 20000, 7) * DT])
for dt in (None, DT):
    _, r = binned_rate_monitor(grid, 1, 5e-3, 0, 2.0, dt)
    assert list(np.round(r[:3] * 5e-3).astype(int)) == [8, 7, 7]
assert np.array_equal(binned_rate_monitor(grid, 1, 5e-3, 0, 2.0, DT)[1],
                      binned_rate_monitor(grid, 1, 5e-3, 0, 2.0)[1])
trains = [poisson(RATE, 2, rng) for _ in range(N)]
t_m, r = binned_rate_monitor(spike_monitor(trains), N, 0.005, 0, 2)
counts = np.histogram(np.concatenate(trains), np.arange(0, 2.0001, 0.005))[0]
assert np.allclose(r, counts / (N * 0.005))

result = fake_result(trains[:50], trains[50:], t_end=2.0)
t_m, r_E, r_I = binned_rate(result, 0.01)
assert len(r_E) == len(r_I) == 200


# --- 2. Poisson population: mean nu, variance nu / (N bin) ----------------

T = 20.0
cells = spike_monitor([on_grid(poisson(RATE, T, rng)) for _ in range(N)])
bins = np.array([0.5, 1, 2, 5, 10, 20, 50]) * 1e-3
variances = []
for b in bins:
    t_m, r = binned_rate_monitor(cells, N, b, 0, T)
    variances.append(r.var())
    assert abs(r.mean() / RATE - 1) < 0.02
    assert abs(r.var() / (RATE / (N * b)) - 1) < 0.1
print("Poisson population: Var(r) / (nu / (N bin)) =",
      np.round(np.array(variances) / (RATE / (N * bins)), 2))


# --- 3. A 5 Hz rate modulation seen with small and large bins -------------

modulated = [modulated_poisson(RATE, 0.8, 5, 1.0, rng) for _ in range(N)]
mod_cells = spike_monitor([on_grid(ts) for ts in modulated])
shown = {b: binned_rate_monitor(mod_cells, N, b, 0, 1.0) for b in (2e-3, 50e-3)}


# --- Figure ---------------------------------------------------------------

fig, ax = panels(3)
raster(ax[0], modulated[:40])
ax[0].set_xlabel('t (ms)')
ax[0].set_ylabel('# neuron')

t = np.linspace(0, 1, 500)
for (b, (t_m, r)), color, lw in zip(shown.items(), (COLORS[0], 'k'), (0.5, 1)):
    ax[1].plot((t_m + b / 2) * 1e3, r, color=color, lw=lw,
               drawstyle='steps-mid', label=rf'$\Delta t$ = {b * 1e3:g} ms')
ax[1].plot(t * 1e3, RATE * (1 + 0.8 * np.cos(2 * np.pi * 5 * t)), color='C3',
           lw=1.5, label='true rate')
ax[1].set_xlabel('t (ms)')
ax[1].set_ylabel('r (Hz)')
legend(ax[1])

ax[2].loglog(bins * 1e3, RATE / (N * bins), color='C3', lw=1,
             label=r'$\nu / (N \Delta t)$')
ax[2].loglog(bins * 1e3, variances, 'o', color='k', markersize=3,
             label='measured')
ax[2].set_xlabel(r'bin width $\Delta t$ (ms)')
ax[2].set_ylabel(r'Var(r) (Hz$^2$)')
legend(ax[2])

style(ax)
save(fig, 'test_pop_rate')
