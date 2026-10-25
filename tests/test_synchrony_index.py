# Tests of measures/synchrony_index.py on well-known cases with known answers.
#
# With sigma the spike-time jitter and P the period of the population
# rhythm, chi is meaningful for sigma << h << P. There, chi^2 ~ nu / f_pop,
# the fraction of population cycles in which a cell fires, plus 1/N:
#   - independent or asynchronous cells          chi ~ 1/sqrt(N)
#   - one cluster, every cell in every cycle      chi ~ 1
#   - every cell in a fraction p of the cycles    chi ~ sqrt(p)
#   - k clusters firing in turn                   chi ~ 1/sqrt(k)
#
# Run from the repository root:
#   python tests/test_synchrony_index.py

import matplotlib.pyplot as plt
import numpy as np

from helpers import DT, fake_result, legend, on_grid, poisson, raster, save, \
    spike_monitor, state_monitor, style
from measures.synchrony_index import synchrony_index, synchrony_index_monitor, \
    synchrony_index_signals

rng = np.random.default_rng(0)
T = 5.0                     # s
N = 200                     # cells
F = 20.0                    # Hz, population rhythm of the synchronous cases
JITTER = 0.2e-3             # s
P_SPARSE = 0.25             # fraction of cycles joined in the sparse case
H = np.array([0.2, 0.5, 1, 2, 5, 10, 20, 50]) * 1e-3     # s


def jittered(times):
    return times + JITTER * rng.standard_normal(times.size)


def cells_of(trains):
    return spike_monitor([on_grid(ts[(ts >= 0) & (ts < T)]) for ts in trains])


# --- 1. Continuous signals: chi = 1 if identical, 1/sqrt(N) if independent

s = rng.standard_normal(5000)
assert np.isclose(synchrony_index_signals(np.tile(s, (50, 1))), 1)
chi_ind = synchrony_index_signals(rng.standard_normal((100, 5000)))
assert abs(chi_ind - 0.1) < 0.01
# shared signal plus independent noise: chi^2 = (a + b/N) / (a + b)
u = s + np.sqrt(3) * rng.standard_normal((100, 5000))
assert abs(synchrony_index_signals(u) ** 2 - (1 + 3 / 100) / 4) < 0.02

result = fake_result([on_grid(poisson(20, 2, rng)) for _ in range(20)],
                     [on_grid(poisson(20, 2, rng)) for _ in range(20)], 2.0)
chi_E, chi_I = synchrony_index(result, 2e-3)
assert 0 < chi_E < 1 and 0 < chi_I < 1


# --- 2. Cells keeping each shared Poisson event with probability p --------

# exact for any kernel: chi^2 = p + (1 - p) / N
common = poisson(50, T, rng)
for p in [0.05, 0.2, 0.5, 1.0]:
    cells = cells_of([common[rng.random(common.size) < p] for _ in range(100)])
    chi2 = synchrony_index_monitor(cells, 100, 2e-3, 0, T) ** 2
    print(f"shared events kept with p = {p:4.2f}: chi^2 = {chi2:.3f} "
          f"(theory {p + (1 - p) / 100:.3f})")
    assert abs(chi2 - (p + (1 - p) / 100)) < 0.02


# --- 3. Well-known cases --------------------------------------------------

cycles = np.arange(0.5 / F, T, 1 / F)          # times of the population rhythm
cases = [
    ('independent\nPoisson',
     [poisson(20, T, rng) for _ in range(N)], 1 / np.sqrt(N)),
    ('regular,\nrandom phases',
     [jittered(np.arange(rng.uniform(0, 1 / F), T, 1 / F)) for _ in range(N)],
     1 / np.sqrt(N)),
    ('one cluster,\nevery cycle',
     [jittered(cycles) for _ in range(N)], 1.0),
    (f'sparse: {P_SPARSE:.0%}\nof the cycles',
     [jittered(cycles[rng.random(cycles.size) < P_SPARSE]) for _ in range(N)],
     np.sqrt(P_SPARSE + (1 - P_SPARSE) / N)),
    ('two clusters\nin antiphase',
     [jittered(cycles + (0.5 / F if n % 2 else 0)) for n in range(N)],
     np.sqrt(0.5)),
]
results = []
for title, trains, theory in cases:
    cells = cells_of(trains)
    chi = np.array([synchrony_index_monitor(cells, N, h, 0, T, block=50)
                    for h in H])
    results.append((title, trains, chi, theory))
    print(f"{title.replace(chr(10), ' '):30s} chi(h = 1 ms) = {chi[2]:.2f} "
          f"(theory {theory:.2f})")
    assert abs(chi[2] - theory) < 0.06       # inside jitter << h << period


# --- Figure ---------------------------------------------------------------

fig, axes = plt.subplots(2, len(results), figsize=(1.8 * len(results), 3.4),
                         gridspec_kw=dict(height_ratios=[1, 1.2]))
plt.subplots_adjust(wspace=0.6, hspace=0.6)
for (ax_raster, ax_chi), (title, trains, chi, theory) in zip(axes.T, results):
    raster(ax_raster, [ts[(ts >= 1) & (ts < 1.15)] - 1 for ts in trains[:30]])
    ax_raster.set_xlim(0, 150)
    ax_raster.set_title(title)
    ax_raster.set_xlabel('t (ms)')

    ax_chi.semilogx(H * 1e3, chi, 'o-', color='k', markersize=3,
                    label=r'measured $\chi$')
    ax_chi.axhline(theory, color='C3', ls='--', lw=1, label='theory')
    ax_chi.axhline(1 / np.sqrt(N), color='0.6', ls=':', lw=1,
                   label=r'$1/\sqrt{N}$')
    for x in (JITTER, 1 / F):                  # jitter and period
        ax_chi.axvline(x * 1e3, color='C0', lw=0.8, alpha=0.6)
    ax_chi.set_ylim(0, 1.1)
    ax_chi.set_xlabel('h (ms)')
axes[0, 0].set_ylabel('# neuron')
axes[1, 0].set_ylabel(r'$\chi$')
handles, labels = axes[1, 0].get_legend_handles_labels()
fig.legend(handles, labels, fontsize=8, frameon=False, ncol=3,
           loc='upper center', bbox_to_anchor=(0.5, 0.02))
style(axes)
save(fig, 'test_synchrony')
