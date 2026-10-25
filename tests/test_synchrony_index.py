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

from helpers import DT, fake_result, legend, on_grid, panels, poisson, raster, \
    save, spike_monitor, state_monitor, style
from measures.synchrony_index import synchrony_index, synchrony_index_monitor, \
    synchrony_index_signals, synchrony_index_voltage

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


# --- 4. Membrane potentials: the checks of section 1 through vE and vI ----
#
# run_brunel(..., record_v=True) adds result['vE'] and result['vI']: Brian
# StateMonitors whose .v is a table of membrane potentials, one row per
# recorded neuron and one column per time step. synchrony_index_voltage
# takes the columns inside [t_start, t_end), removes the units and applies
# the formula of section 1 (synchrony_index_signals) to that table.
#
# Section 1 already tests the formula. Here the same known cases are built
# as fake voltage recordings (state_monitor turns a table in mV into an
# object like a StateMonitor), so they also test that the voltages are
# read correctly from the result, separately for E and I, and that the
# time window is applied.

n_v = 50                        # recorded neurons (rows)
n_t = int(round(1.0 / DT))      # 1 s at the time step of run_brunel (columns)
t = np.arange(n_t) * DT         # s, time of each column
# one random voltage trace (mV) fluctuating around 15 mV with variance 1
shared = 15 + rng.standard_normal(n_t)

# 4a. A result simulated without record_v has no vE: the function must
# stop with a KeyError (telling to use record_v=True) instead of crashing
# somewhere else or returning a wrong number. The result of section 1 has
# no voltages, so it is used here.
try:
    synchrony_index_voltage(result)
    raise AssertionError("missing membrane potentials not detected")
except KeyError:
    pass

# 4b. (= check 1) All E neurons have the same voltage trace: the
# population average is that trace itself, it fluctuates exactly as much
# as each neuron, so chi = 1.
# 4c. (= check 2) Every I neuron has its own independent random trace:
# averaging n_v independent traces divides their variance by n_v, so
# chi^2 = 1/n_v and chi = 1/sqrt(50) ~ 0.14 (the tolerance allows for
# the finite number of samples).
v_same = np.tile(shared, (n_v, 1))
v_indep = 15 + rng.standard_normal((n_v, n_t))
result['vE'] = state_monitor(v_same)
result['vI'] = state_monitor(v_indep)
chi_vE, chi_vI = synchrony_index_voltage(result)
print(f"membrane potentials: identical chi = {chi_vE:.3f} (theory 1), "
      f"independent chi = {chi_vI:.3f} (theory {1 / np.sqrt(n_v):.3f})")
assert np.isclose(chi_vE, 1)
assert abs(chi_vI - 1 / np.sqrt(n_v)) < 0.01

# the cases of section 4 for the figure: (title, voltages, time shown (s),
# measured chi and theory)
v_cases = [('identical', v_same, 0.05,
            rf'$\chi$ = {chi_vE:.2f} (theory 1)'),
           ('independent', v_indep, 0.05,
            rf'$\chi$ = {chi_vI:.2f} (theory {1 / np.sqrt(n_v):.2f})')]

# 4d. (= check 3) Partly synchronous: each E neuron = the shared trace
# (variance a = 1, common to all) + its own private noise (variance b = 3).
# In the average the shared part stays whole and the private noise
# shrinks to b/N, so chi^2 = (a + b/N) / (a + b) = (1 + 3/50) / 4 ~ 0.27.
v = shared + np.sqrt(3) * rng.standard_normal((n_v, n_t))
result['vE'] = state_monitor(v)
chi2 = synchrony_index_voltage(result)[0] ** 2
print(f"membrane potentials: shared + private chi^2 = {chi2:.3f} "
      f"(theory {(1 + 3 / n_v) / 4:.3f})")
assert abs(chi2 - (1 + 3 / n_v) / 4) < 0.02
v_cases.append(('shared + private', v, 0.05,
                rf'$\chi$ = {np.sqrt(chi2):.2f} '
                rf'(theory {np.sqrt((1 + 3 / n_v) / 4):.2f})'))

# 4e. Time window (t_start, t_end). The E neurons have the same trace in
# the middle of the recording, but before 0.15 s and after 0.85 s each one
# sits at its own random constant potential between 10 and 20 mV (like the
# random initial potentials of run_brunel at the start of a simulation).
# - Window [0.2 s, 0.8 s): only the identical part is used, so chi = 1.
#   This fails if t_start or t_end were ignored.
# - Whole recording: the random parts differ from neuron to neuron and
#   partly cancel in the average, so chi drops well below 1 (~0.6).
v = np.tile(shared, (n_v, 1))
edges = (t < 0.15) | (t >= 0.85)
v[:, edges] = rng.uniform(10, 20, (n_v, 1))
result['vE'] = state_monitor(v)
chi_window = synchrony_index_voltage(result, 0.2, 0.8)[0]
chi_whole = synchrony_index_voltage(result)[0]
assert np.isclose(chi_window, 1)
assert chi_whole < 0.9
v_cases.append(('random start and end', v, 1.0,
                rf'$\chi$ = {chi_window:.2f} in [0.2, 0.8) s (theory 1)'
                f'\nwhole recording: {chi_whole:.2f}'))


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


# --- Figure of section 4: membrane potentials -----------------------------

# 5 of the n_v neurons, stacked 15 mV apart so that each trace is visible;
# the first 50 ms, or the whole second for the window case, with the
# window [t_start, t_end) = [0.2, 0.8) s shaded
fig, axes = panels(len(v_cases), width=2.2, height=2.2)
for ax, (title, v, t_shown, chi_text) in zip(axes, v_cases):
    shown = t < t_shown
    for k in range(5):
        ax.plot(t[shown] * 1e3, v[k, shown] + 15 * k, color='k', lw=0.5)
    ax.set_title(f'{title}\n{chi_text}')
    ax.set_xlabel('t (ms)')
    ax.set_yticks([])
axes[-1].axvspan(200, 800, color='C0', alpha=0.15, lw=0)
axes[0].set_ylabel('V of 5 neurons')
style(axes)
save(fig, 'test_synchrony_index_voltage')
