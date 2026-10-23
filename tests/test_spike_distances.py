# Tests of measures/spike_distances.py (ISI- and SPIKE-distance) on cases
# with known answers.
#
# The values are checked against PySpike 0.9.0 (Mulansky and Kreuz 2016).
# If PySpike can be imported they are also compared with it on random spike
# trains; PySpike is not a dependency of this repository.
#
# Run from the repository root:
#   python tests/test_spike_distances.py

import numpy as np

from helpers import COLORS, fake_result, legend, on_grid, panels, poisson, \
    save, style
from measures.spike_distances import (isi_distance, isi_distance_pair,
                                      isi_profile, spike_distance,
                                      spike_distance_pair, spike_profile)

try:
    import pyspike
except ImportError:
    pyspike = None

rng = np.random.default_rng(0)
T = 2.0                     # s
RATE = 20.0                 # Hz


# --- 1. ISI-distance: relative difference of the current intervals -------

# I_A = 10 ms, I_B = 20 ms everywhere -> D_I(t) = 0.5
periodic_10, periodic_20 = np.arange(100) * 0.01, np.arange(50) * 0.02
assert np.isclose(isi_distance_pair(periodic_10, periodic_20, 0, 1), 0.5)
# A = [0.4, 0.5], B = [0.5] on [0, 1]: I_A = 0.4, 0.1, 0.5 (edge intervals
# from the auxiliary spikes), I_B = 0.5, so D_I = 0.4*0.2 + 0.1*0.8 = 0.16
assert np.isclose(isi_distance_pair([0.4, 0.5], [0.5], 0, 1), 0.16)
# before 0.05, I_A = max(0.05, 0.4) = 0.4 (PySpike edge convention)
assert np.isclose(isi_distance_pair([0.05, 0.45], [0.45], 0, 1), 0.05)
a = on_grid(poisson(RATE, T, rng))
assert isi_distance_pair(a, a, 0, T) == 0


# --- 2. SPIKE-distance: spike-time differences weighted by the intervals --

# A = [0.5], B = [0.6] on [0, 1]: Delta t = 0.1 for every corner spike, so
# S(t) = 0.2 / (x_ISI_A + x_ISI_B) and D_S = 0.6 * 0.2/1.1 + 0.4 * 0.2/0.9
assert np.isclose(spike_distance_pair([0.5], [0.6], 0, 1), 98 / 495)
assert spike_distance_pair(a, a, 0, T) == 0

# reference values from PySpike 0.9.0, the second case with spikes at both
# edges and a coincident spike
cases = [([0.012, 0.087, 0.211, 0.256, 0.433, 0.618, 0.640, 0.902],
          [0.054, 0.110, 0.243, 0.390, 0.395, 0.701, 0.950],
          0.2324500746156254, 0.22488891565429298),
         ([0.0, 0.3, 0.35, 0.8], [0.1, 0.3, 1.0],
          0.37857142857142845, 0.22445896720376868)]
for x, y, ref_isi, ref_spike in cases:
    assert np.isclose(isi_distance_pair(x, y, 0, 1), ref_isi, atol=1e-12)
    assert np.isclose(spike_distance_pair(x, y, 0, 1), ref_spike, atol=1e-12)

if pyspike is not None:
    check = np.random.default_rng(1)
    worst = 0.0
    for _ in range(500):
        x, y = [np.unique(np.round(check.uniform(0.2, 2, n), 3))
                for n in check.integers(1, 40, 2)]
        sx, sy = pyspike.SpikeTrain(x, [0.2, 2]), pyspike.SpikeTrain(y, [0.2, 2])
        worst = max(worst,
                    abs(isi_distance_pair(x, y, 0.2, 2) - pyspike.isi_distance(sx, sy)),
                    abs(spike_distance_pair(x, y, 0.2, 2) - pyspike.spike_distance(sx, sy)))
    print(f"PySpike {pyspike.__version__}, 500 random pairs: max difference "
          f"{worst:.1e}")
    assert worst < 1e-12
else:
    print("PySpike not installed: compared with its reference values only")

result = fake_result([on_grid(poisson(RATE, 1, rng)) for _ in range(5)],
                     [on_grid(poisson(RATE, 1, rng)) for _ in range(5)], 1.0)
for function in (isi_distance, spike_distance):
    d_E, d_I = function(result, n_pairs=10)
    assert d_E.shape == (10,) and np.all((d_E >= 0) & (d_E <= 1))


# --- 3. Same rate, shifted in time: ISI-distance 0, SPIKE-distance > 0 ----

# two 10 Hz clocks shifted by 30 ms: identical intervals everywhere, so the
# ISI profile is 0, while the SPIKE profile sees the misalignment: every
# corner spike is 30 ms from the other train and all intervals are 100 ms,
# so S(t) = 0.03 / 0.1 = 0.3
clock = np.arange(0.05, 1, 0.1)
shifted = clock + 0.03
isi_edges, isi_values = isi_profile(clock, shifted, 0, 1)
spike_edges, s_start, s_end = spike_profile(clock, shifted, 0, 1)
inner = (isi_edges[:-1] >= clock[0]) & (isi_edges[1:] <= shifted[-1])
assert np.allclose(isi_values[inner], 0)
inner = (spike_edges[:-1] >= clock[0]) & (spike_edges[1:] <= shifted[-1])
assert np.allclose(s_start[inner], 0.3) and np.allclose(s_end[inner], 0.3)

# both grow with the jitter of a copy of the same train
sigmas = np.array([0, 1, 2, 5, 10, 20, 50]) * 1e-3
d_isi, d_spike = [], []
for s in sigmas:
    copies = [on_grid(a + s * rng.standard_normal(a.size)) for _ in range(5)]
    copies = [c[(c >= 0) & (c <= T)] for c in copies]
    d_isi.append(np.mean([isi_distance_pair(a, c, 0, T) for c in copies]))
    d_spike.append(np.mean([spike_distance_pair(a, c, 0, T) for c in copies]))
assert d_isi[0] == 0 and d_spike[0] == 0
assert d_isi[-1] > 0.2 and d_spike[-1] > 0.2


# --- Figure ---------------------------------------------------------------

fig, ax = panels(3, width=2.0)
for ts, row in ((clock, 1), (shifted, 0)):
    ax[0].plot(ts * 1e3, np.full(ts.size, row), '|', color='k', markersize=8)
ax[0].set_yticks([0, 1], ['B', 'A'])
ax[0].set_ylim(-0.7, 1.7)
ax[0].set_xlabel('t (ms)')
ax[0].set_title('10 Hz clocks, 30 ms apart')

ax[1].stairs(isi_values, isi_edges * 1e3, color=COLORS[0], lw=1.5,
             label='ISI')
for t0, t1, v0, v1 in zip(spike_edges[:-1], spike_edges[1:], s_start, s_end):
    ax[1].plot([t0 * 1e3, t1 * 1e3], [v0, v1], color='k', lw=1)
ax[1].plot([], [], color='k', label='SPIKE')
ax[1].set_ylim(-0.03, 0.6)
ax[1].set_xlabel('t (ms)')
ax[1].set_ylabel('dissimilarity profile')
legend(ax[1])

ax[2].plot(sigmas * 1e3, d_isi, 'o-', color=COLORS[0], markersize=3,
           label=r'$D_I$')
ax[2].plot(sigmas * 1e3, d_spike, 'o-', color='k', markersize=3,
           label=r'$D_S$')
ax[2].set_xlabel('jitter (ms)')
ax[2].set_ylabel('distance')
ax[2].set_title('train vs jittered copy')
legend(ax[2])

style(ax)
save(fig, 'test_spike_distances')
