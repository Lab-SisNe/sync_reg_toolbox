# Tests of measures/CV2.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_CV2.py

import numpy as np
from scipy import integrate, stats

from helpers import COLORS, fake_result, gamma_process, legend, panels, \
    save, spike_monitor, style
from measures.ISI_CV import isi_cv_monitor
from measures.CV2 import cv2, cv2_monitor

rng = np.random.default_rng(0)
T = 20.0                    # s
RATE = 20.0                 # Hz
N = 200                     # cells
K = [0.5, 1, 2, 4, 10, 50]  # gamma orders: 1 = Poisson, large = regular


def theory(k):
    """CV2 of a gamma process of order k: 2 E|2B - 1|, B ~ Beta(k, k)"""
    # 2 |I_2 - I_1| / (I_2 + I_1) = 2 |2B - 1| with B ~ Beta(k, k)
    return 2 * integrate.quad(lambda b: abs(2 * b - 1)
                              * stats.beta.pdf(b, k, k), 0, 1)[0]


# --- 1. Definition on a hand-made train; fewer than 3 spikes give NaN ------

monitor = spike_monitor([np.array([0.0, 0.1, 0.3, 0.4]), np.array([0.2, 0.5])])
values = cv2_monitor(monitor, 3)
# pairs (0.1, 0.2) and (0.2, 0.1): 2 * 0.1 / 0.3 each
assert np.isclose(values[0], 2 * 0.1 / 0.3)
assert np.isnan(values[1]) and np.isnan(values[2])       # 2 spikes, silent
# only spikes in [t_start, t_end) count: [0.1, 0.3, 0.4] has 2 intervals
assert np.isfinite(cv2_monitor(monitor, 1, t_start=0.05, t_end=0.45)[0])
assert np.isnan(cv2_monitor(monitor, 1, t_start=0.05, t_end=0.35)[0])

result = fake_result([np.array([0.0, 0.1, 0.3, 0.4])], [np.array([0.1])], 1.0)
values_E, values_I = cv2(result)
assert np.isclose(values_E[0], values[0]) and np.isnan(values_I[0])


# --- 2. Gamma processes of order k ----------------------------------------

measured = []
for k in K:
    trains = [gamma_process(k, RATE, T, rng) for _ in range(N)]
    measured.append(np.nanmean(cv2_monitor(spike_monitor(trains), N)))
    print(f"k = {k:4}: CV2 = {measured[-1]:.3f} (theory {theory(k):.3f})")
    assert abs(measured[-1] - theory(k)) < 0.03 * max(theory(k), 0.2)


# --- 3. Clock-like firing whose rate steps from 10 to 40 Hz ----------------

# order-100 gamma (CV 0.1) at 10 Hz for T/2, then at 40 Hz for T/2
def stepping(k=100):
    first = gamma_process(k, 10, T / 2, rng)
    return np.concatenate([first, T / 2 + gamma_process(k, 40, T / 2, rng)])


constant_cells = spike_monitor([gamma_process(100, 20, T, rng)
                                for _ in range(N)])
step_cells = spike_monitor([stepping() for _ in range(N)])
constant = cv2_monitor(constant_cells, N)
step = cv2_monitor(step_cells, N)
# for comparison, the global CV_ISI is inflated by the rate step
cv_constant = np.nanmean(isi_cv_monitor(constant_cells, N))
cv_step = np.nanmean(isi_cv_monitor(step_cells, N))
assert cv_step > 5 * cv_constant
print(f"rate step 10 -> 40 Hz: CV2 = {np.nanmean(step):.3f}, "
      f"constant rate: {np.nanmean(constant):.3f}")
# the rate step changes a single pair of adjacent intervals: CV2 unchanged
assert abs(np.nanmean(step) - np.nanmean(constant)) < 0.01


# --- Figure ---------------------------------------------------------------

fig, ax = panels(2)
k_line = np.logspace(np.log10(0.4), np.log10(60), 100)
ax[0].semilogx(k_line, [theory(k) for k in k_line], color='C3', lw=1,
               label='theory')
ax[0].semilogx(K, measured, 'o', color='k', markersize=3, label='measured')
ax[0].set_xlabel('gamma order k')
ax[0].set_ylabel(r'$\mathrm{CV_2}$')
legend(ax[0])

x = np.arange(2)
ax[1].bar(x - 0.2, [cv_constant, cv_step], width=0.4, color=COLORS[0],
          label=r'$\mathrm{CV_{ISI}}$')
ax[1].bar(x + 0.2, [np.nanmean(constant), np.nanmean(step)], width=0.4,
          color='k', label=r'$\mathrm{CV_2}$')
ax[1].set_xticks(x, ['constant', 'step'])
ax[1].set_ylabel('mean over cells')
legend(ax[1])

style(ax)
save(fig, 'test_CV2')
