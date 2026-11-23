# Tests of measures/ISI_hist.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_ISI_hist.py

import numpy as np
from scipy import stats

from helpers import DT, fake_result, gamma_process, panels, save, \
    spike_monitor, style
from measures.ISI_hist import isi_bins, isi_histogram, isi_histogram_monitor, \
    neuron_isis_monitor, pooled_isi_monitor

rng = np.random.default_rng(0)
T = 50.0                    # s
RATE = 20.0                 # Hz
N = 50                      # cells


# --- 1. Definition: intervals between consecutive spikes of each neuron ----

trains = [np.array([0.1, 0.3, 0.7]), np.array([0.2, 0.25])]
monitor = spike_monitor(trains)
assert np.allclose(neuron_isis_monitor(monitor, 0), [0.2, 0.4])
assert np.allclose(np.sort(pooled_isi_monitor(monitor)), [0.05, 0.2, 0.4])
assert np.allclose(pooled_isi_monitor(monitor, t_start=0.15, t_end=0.5),
                   [0.05])                         # only 0.2 and 0.25 left
# bins [m 0.1, (m + 1) 0.1): the ISIs 0.05, 0.2 and 0.4 are in bins 0, 2
# and 4, although in floats 0.3 - 0.1 = 0.19999999999999998 and
# 0.7 - 0.3 = 0.39999999999999997
edges, counts = isi_histogram_monitor(monitor, bin_size=0.1)
assert list(counts) == [1, 0, 1, 0, 1]
assert np.allclose(edges, [0, 0.1, 0.2, 0.3, 0.4, 0.5])

result = fake_result(trains, [np.array([0.1, 0.4])], t_end=1.0)
edges, h_E, h_I = isi_histogram(result, bin_size=0.1)
assert h_E.sum() == 3 and h_I.sum() == 1 and len(h_E) == len(h_I)

# ISIs exactly on a bin edge on the simulation grid are in the upper bin,
# with dt (whole steps) and without (rounding margin). Each neuron fires
# twice, gap steps apart, at its own place on the grid; times are built as
# step * DT, as a simulator records them. With bins of 1 step (0.1 ms) or
# 10 steps (1 ms), every ISI must be in bin gap // bin_steps.
starts = np.arange(0, round(T / DT) - 50, 1009)     # ~500 places, 0-50 s
for gap in (49, 50):
    monitor = spike_monitor([np.array([s, s + gap]) * DT for s in starts])
    for dt in (None, DT):
        for bin_steps in (1, 10):
            _, counts = isi_histogram_monitor(monitor, bin_steps * DT, dt=dt)
            assert counts[gap // bin_steps] == len(starts)
# with dt, ISIs off the grid and bins that are not whole steps are rejected
for isi, bin_size in [(0.5 * DT, 10 * DT), (50 * DT, 2.5 * DT)]:
    try:
        isi_bins(np.array([isi]), bin_size, DT)
        raise AssertionError("ISI off the grid or bin_size off the grid "
                             "accepted")
    except ValueError:
        pass


# --- 2. Gamma processes: the histogram follows the gamma density ----------

cases = [(1, 'Poisson (k = 1)'), (4, 'gamma, k = 4'), (50, 'regular, k = 50')]
densities = []
for k, title in cases:
    trains = [gamma_process(k, RATE, T, rng) for _ in range(N)]
    monitor = spike_monitor(trains)
    isi = pooled_isi_monitor(monitor)
    assert isi.size == sum(len(ts) - 1 for ts in trains)
    edges, counts = isi_histogram_monitor(monitor, bin_size=2e-3, max_isi=0.2)
    density = counts / (isi.size * 2e-3)
    theory = stats.gamma.pdf(edges[:-1] + 1e-3, k, scale=1 / (k * RATE))
    # mean interval 1/rate, and the histogram matches the density
    print(f"{title:16s} mean ISI {isi.mean() * 1e3:.1f} ms (expected "
          f"{1e3 / RATE:.1f}), max |density - theory| / max = "
          f"{np.abs(density - theory).max() / theory.max():.3f}")
    assert abs(isi.mean() * RATE - 1) < 0.02
    assert np.abs(density - theory).max() < 0.1 * theory.max()
    densities.append((edges, density, k, title))


# --- Figure ---------------------------------------------------------------

fig, ax = panels(3)
for a, (edges, density, k, title) in zip(ax, densities):
    a.bar(edges[:-1] * 1e3, density, width=2, align='edge', color='k')
    t = np.linspace(1e-4, 0.2, 400)
    a.plot(t * 1e3, stats.gamma.pdf(t, k, scale=1 / (k * RATE)), color='C3',
           lw=1)
    a.set_xlim(0, 200)
    a.set_title(title)
    a.set_xlabel('ISI (ms)')
ax[0].set_ylabel('density (1/s)')
style(ax)
save(fig, 'test_ISI_hist')
