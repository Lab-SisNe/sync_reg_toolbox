# Tests of measures/LV.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_LV.py

import numpy as np
from scipy import integrate, stats

from helpers import COLORS, fake_result, gamma_process, legend, panels, \
    save, spike_monitor, style
from measures.ISI_CV import isi_cv_monitor
from measures.LV import lv, lv_monitor

rng = np.random.default_rng(0)
T = 20.0                    # s
RATE = 20.0                 # Hz
N = 200                     # cells
K = [0.5, 1, 2, 4, 10, 50]  # gamma orders: 1 = Poisson, large = regular


def theory(k):
    """LV of a gamma process of order k: 3 / (2k + 1)"""
    return 3 / (2 * k + 1)


# --- 1. Definition on a hand-made train; fewer than 3 spikes give NaN ------

monitor = spike_monitor([np.array([0.0, 0.1, 0.3, 0.4]), np.array([0.2, 0.5])])
values = lv_monitor(monitor, 3)
# pairs (0.1, 0.2) and (0.2, 0.1): 3 * mean of (0.1 / 0.3)^2
assert np.isclose(values[0], 3 * (0.1 / 0.3) ** 2)
assert np.isnan(values[1]) and np.isnan(values[2])       # 2 spikes, silent
# only spikes in [t_start, t_end) count: [0.1, 0.3, 0.4] has 2 intervals
assert np.isfinite(lv_monitor(monitor, 1, t_start=0.05, t_end=0.45)[0])
assert np.isnan(lv_monitor(monitor, 1, t_start=0.05, t_end=0.35)[0])

result = fake_result([np.array([0.0, 0.1, 0.3, 0.4])], [np.array([0.1])], 1.0)
values_E, values_I = lv(result)
assert np.isclose(values_E[0], values[0]) and np.isnan(values_I[0])


# --- 2. Gamma processes of order k ----------------------------------------

measured = []
for k in K:
    trains = [gamma_process(k, RATE, T, rng) for _ in range(N)]
    measured.append(np.nanmean(lv_monitor(spike_monitor(trains), N)))
    print(f"k = {k:4}: LV = {measured[-1]:.3f} (theory {theory(k):.3f})")
    assert abs(measured[-1] - theory(k)) < 0.03 * max(theory(k), 0.2)


# --- 3. Clock-like firing whose rate steps from 10 to 40 Hz ----------------

# order-100 gamma (CV 0.1) at 10 Hz for T/2, then at 40 Hz for T/2
def stepping(k=100):
    first = gamma_process(k, 10, T / 2, rng)
    return np.concatenate([first, T / 2 + gamma_process(k, 40, T / 2, rng)])


constant_cells = spike_monitor([gamma_process(100, 20, T, rng)
                                for _ in range(N)])
step_cells = spike_monitor([stepping() for _ in range(N)])
constant = lv_monitor(constant_cells, N)
step = lv_monitor(step_cells, N)
# for comparison, the global CV_ISI is inflated by the rate step
cv_constant = np.nanmean(isi_cv_monitor(constant_cells, N))
cv_step = np.nanmean(isi_cv_monitor(step_cells, N))
assert cv_step > 5 * cv_constant
print(f"rate step 10 -> 40 Hz: LV = {np.nanmean(step):.3f}, "
      f"constant rate: {np.nanmean(constant):.3f}")
# the rate step changes a single pair of adjacent intervals: LV unchanged
assert abs(np.nanmean(step) - np.nanmean(constant)) < 0.01


# --- Figure ---------------------------------------------------------------

fig, ax = panels(2)
k_line = np.logspace(np.log10(0.4), np.log10(60), 100)
ax[0].semilogx(k_line, [theory(k) for k in k_line], color='C3', lw=1,
               label='theory')
ax[0].semilogx(K, measured, 'o', color='k', markersize=3, label='measured')
ax[0].set_xlabel('gamma order k')
ax[0].set_ylabel(r'$L_V$')
legend(ax[0])

x = np.arange(2)
ax[1].bar(x - 0.2, [cv_constant, cv_step], width=0.4, color=COLORS[0],
          label=r'$\mathrm{CV_{ISI}}$')
ax[1].bar(x + 0.2, [np.nanmean(constant), np.nanmean(step)], width=0.4,
          color='k', label=r'$L_V$')
ax[1].set_xticks(x, ['constant', 'step'])
ax[1].set_ylabel('mean over cells')
legend(ax[1])

style(ax)
save(fig, 'test_LV')
