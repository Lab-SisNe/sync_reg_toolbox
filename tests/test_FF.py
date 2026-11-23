# Tests of measures/FF.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_FF.py

import numpy as np

from helpers import DT, fake_result, gamma_process, legend, panels, poisson, \
    save, spike_monitor, style
from measures.FF import fano_factor, fano_factor_monitor

rng = np.random.default_rng(0)
T = 200.0                   # s
RATE = 20.0                 # Hz
N = 50                      # cells


# --- 1. Definition: Var / mean of the counts in consecutive windows -------

# windows [0, 0.1), [0.1, 0.2), [0.2, 0.3): neuron 0 has counts 2, 0, 1
# (mean 1, sample variance 1, F = 1), neuron 1 has 1, 1, 1 (F = 0), and
# neuron 2 is silent (NaN). 0.3 / 0.1 is 2.9999999999999996 in floats, but
# the window [0, 0.3) holds 3 whole windows.
cells = spike_monitor([np.array([0.01, 0.05, 0.25]),
                       np.array([0.05, 0.15, 0.25]), np.array([])])
ff = fano_factor_monitor(cells, 3, 0.1, 0.0, 0.3)
assert np.isclose(ff[0], 1) and ff[1] == 0 and np.isnan(ff[2])

# spikes exactly on a window edge on the simulation grid are in the window
# that starts there, with dt (whole steps) and without (margin). Neuron j
# fires at the start of window j of [0.2, 20.2) (an edge) and 50 ms later:
# with both spikes in window j, F = 2 for every neuron; with the edge spike
# in window j - 1 it would be (n - 2) / (n - 1), n = 200 windows.
trains = [np.array([2000 + 1000 * j, 2500 + 1000 * j]) * DT
          for j in range(200)]
for dt in (None, DT):
    ff = fano_factor_monitor(spike_monitor(trains), 200, 0.1, 0.2, 20.2, dt)
    assert np.allclose(ff, 2)

result = fake_result([poisson(RATE, 2, rng) for _ in range(5)],
                     [poisson(RATE, 2, rng) for _ in range(5)], t_end=2.0)
ff_E, ff_I = fano_factor(result, bin_size=0.1)
assert ff_E.shape == (5,) and ff_I.shape == (5,)


# --- 2. Renewal processes: F = 1 for Poisson at any w; F -> 1/k for -------
# --- gamma intervals of order k once a window holds many intervals --------

windows = np.array([0.01, 0.03, 0.1, 0.3, 1.0])
curves = {}
for k in (1, 4):
    cells = spike_monitor([gamma_process(k, RATE, T, rng) for _ in range(N)])
    curves[k] = np.array([np.nanmean(fano_factor_monitor(cells, N, w, 0.0, T))
                          for w in windows])
    print(f"gamma k = {k}: mean F", np.round(curves[k], 3),
          f"(expected 1 for k = 1, -> {1 / k:.2f} at long windows)")
assert np.all(np.abs(curves[1] - 1) < 0.05)
assert abs(curves[4][-1] - 0.25) < 0.05


# --- Figure ---------------------------------------------------------------

fig, ax = panels(1)
for k, color in ((1, 'k'), (4, 'C0')):
    ax[0].semilogx(windows * 1e3, curves[k], 'o-', color=color, markersize=3,
                   label=f'gamma, k = {k}')
    ax[0].axhline(1 / k, color=color, lw=0.8, ls='--')
ax[0].set_xlabel('window w (ms)')
ax[0].set_ylabel('mean F')
ax[0].set_ylim(0, 1.2)
legend(ax[0])
style(ax)
save(fig, 'test_FF')
