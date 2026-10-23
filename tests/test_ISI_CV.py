# Tests of measures/ISI_CV.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_ISI_CV.py

import numpy as np
from scipy import integrate, stats

from helpers import COLORS, fake_result, gamma_process, legend, panels, \
    save, spike_monitor, style
from measures.ISI_CV import isi_cv, isi_cv_monitor

rng = np.random.default_rng(0)
T = 20.0                    # s
RATE = 20.0                 # Hz
N = 200                     # cells
K = [0.5, 1, 2, 4, 10, 50]  # gamma orders: 1 = Poisson, large = regular


def theory(k):
    """CV_ISI of a gamma process of order k: 1/sqrt(k)"""
    return 1 / np.sqrt(k)


# --- 1. Definition on a hand-made train; fewer than 3 spikes give NaN ------

monitor = spike_monitor([np.array([0.0, 0.1, 0.3, 0.4]), np.array([0.2, 0.5])])
values = isi_cv_monitor(monitor, 3)
# intervals 0.1, 0.2, 0.1: mean 0.1333, sample std 0.0577
assert np.isclose(values[0], np.std([0.1, 0.2, 0.1], ddof=1) / (0.4 / 3))
assert np.isnan(values[1]) and np.isnan(values[2])       # 2 spikes, silent
# only spikes in [t_start, t_end) count: [0.1, 0.3, 0.4] has 2 intervals
assert np.isfinite(isi_cv_monitor(monitor, 1, t_start=0.05, t_end=0.45)[0])
assert np.isnan(isi_cv_monitor(monitor, 1, t_start=0.05, t_end=0.35)[0])

result = fake_result([np.array([0.0, 0.1, 0.3, 0.4])], [np.array([0.1])], 1.0)
values_E, values_I = isi_cv(result)
assert np.isclose(values_E[0], values[0]) and np.isnan(values_I[0])


# --- 2. Gamma processes of order k ----------------------------------------

measured = []
for k in K:
    trains = [gamma_process(k, RATE, T, rng) for _ in range(N)]
    measured.append(np.nanmean(isi_cv_monitor(spike_monitor(trains), N)))
    print(f"k = {k:4}: CV_ISI = {measured[-1]:.3f} (theory {theory(k):.3f})")
    assert abs(measured[-1] - theory(k)) < 0.03 * max(theory(k), 0.2)


# --- 3. Clock-like firing whose rate steps from 10 to 40 Hz ----------------

# exact CV of the pooled intervals: weights of the 10 and 40 Hz intervals
w1, w2 = 10 / 50, 40 / 50                  # 10 * T/2 and 40 * T/2 intervals
a, b, c2 = 1 / 10, 1 / 40, 1 / 100         # mean intervals, CV^2 of order 100
mean = w1 * a + w2 * b
cv_step = np.sqrt((w1 * a**2 + w2 * b**2) * (1 + c2) - mean**2) / mean

# order-100 gamma (CV 0.1) at 10 Hz for T/2, then at 40 Hz for T/2
def stepping(k=100):
    first = gamma_process(k, 10, T / 2, rng)
    return np.concatenate([first, T / 2 + gamma_process(k, 40, T / 2, rng)])


constant = isi_cv_monitor(spike_monitor([gamma_process(100, 20, T, rng)
                                   for _ in range(N)]), N)
step = isi_cv_monitor(spike_monitor([stepping() for _ in range(N)]), N)
print(f"rate step 10 -> 40 Hz: CV_ISI = {np.nanmean(step):.3f} "
      f"(theory {cv_step:.3f}), constant rate: {np.nanmean(constant):.3f}")
assert abs(np.nanmean(step) - cv_step) < 0.03       # inflated by the drift
assert abs(np.nanmean(constant) - 0.1) < 0.01


# --- Figure ---------------------------------------------------------------

fig, ax = panels(2)
k_line = np.logspace(np.log10(0.4), np.log10(60), 100)
ax[0].semilogx(k_line, [theory(k) for k in k_line], color='C3', lw=1,
               label='theory')
ax[0].semilogx(K, measured, 'o', color='k', markersize=3, label='measured')
ax[0].set_xlabel('gamma order k')
ax[0].set_ylabel(r'$\mathrm{CV_{ISI}}$')
legend(ax[0])

bins = np.linspace(0, 1, 51)
ax[1].hist(constant, bins=bins, color=COLORS[0], alpha=0.6,
           label='constant rate')
ax[1].hist(step, bins=bins, color=COLORS[2], alpha=0.6, label='rate step')
ax[1].axvline(cv_step, color='C3', lw=1)
ax[1].set_xlabel(r'$\mathrm{CV_{ISI}}$')
ax[1].set_ylabel('count')
legend(ax[1])

style(ax)
save(fig, 'test_ISI_CV')
