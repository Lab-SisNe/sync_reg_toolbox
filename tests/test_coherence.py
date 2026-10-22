# Simple examples of measures/coherence.py with known answers, and a figure
# with each pair of signals next to their coherence.
#
# Run from the repository root:
#   python tests/test_coherence.py

import os
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal
from brian2 import Hz, second

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from measures.coherence import coherence

RUN_NETWORK = True          # set to False to skip the Brunel simulation

DT = 1e-3                   # s, sampling step of the example signals
T = 100.0                   # s, duration
SEG = 0.5                   # s, Welch segment length (2 Hz resolution)
K = int(2 * T / SEG) - 1    # number of segments (50% overlap)

t = np.arange(0, T, DT)
rng = np.random.default_rng(0)


# --- 1. Same result as scipy.signal.coherence -----------------------------

x = rng.standard_normal(t.size)
y = x + rng.standard_normal(t.size)
f, C = coherence(x, y, DT, SEG)
assert np.allclose(C, scipy.signal.coherence(x, y, fs=1 / DT,
                                             nperseg=int(SEG / DT))[1])


# --- 2. Shared component plus independent noise: C = 1/4 ------------------

# x = s + n_x, y = s + n_y, all white with equal variance:
# C = var(s)^2 / (var(s) + var(n))^2 = 1/4 at every frequency
s = rng.standard_normal(t.size)
x_shared = s + rng.standard_normal(t.size)
y_shared = s + rng.standard_normal(t.size)
f, C_shared = coherence(x_shared, y_shared, DT, SEG)
print(f"shared + noise: mean C = {C_shared.mean():.3f} (expected 0.25)")
assert abs(C_shared.mean() - 0.25) < 0.02


# --- 3. Scaled and delayed copy: C = 1 (amplitude and lag do not matter) --

x_copy = rng.standard_normal(t.size)
y_copy = 3 * np.roll(x_copy, 5)              # 3 times larger, 5 ms later
f, C_copy = coherence(x_copy, y_copy, DT, SEG)
print(f"scaled delayed copy: median C = {np.median(C_copy):.3f} "
      f"(expected ~1)")
assert np.median(C_copy) > 0.95


# --- 4. Independent signals: C ~ 1/K (finite-sample bias), not 0 ----------

x_ind = rng.standard_normal(t.size)
y_ind = rng.standard_normal(t.size)
f, C_ind = coherence(x_ind, y_ind, DT, SEG)
print(f"independent: mean C = {C_ind.mean():.4f} (1/K = {1 / K:.4f})")
assert C_ind.mean() < 3 / K


# --- 5. Brunel network ---------------------------------------------------

if RUN_NETWORK:
    from measures.LFP import filtered_population_activity, phenomenological_lfp
    from network.run_brunel import run_brunel

    result = run_brunel()
    k0 = int(0.2 / 1e-4)                    # drop the 0.2 s transient

    # (a) proxy L(t) vs E population rate. L is a linear filter of the E
    # (and I) rate, so C is close to 1 at all frequencies by construction
    L, S_E, S_I, dt_net = phenomenological_lfp(result)  # tau 5/10 ms, w 1/0.5
    rate_E = np.asarray(result['rateE'].rate / Hz)
    f_net, C_rate = coherence(L[k0:], rate_E[k0:], dt_net, segment_length=0.1)
    print(f"Brunel, L vs E rate: median C = {np.median(C_rate):.2f}")

    # (b) two "areas": filtered spikes (tau = 5 ms) of two disjoint halves
    # of the E population. Coherent only where they share fluctuations
    ids = np.asarray(result['spE'].i)
    ts = np.asarray(result['spE'].t / second)
    half = result['NE'] // 2
    t_end = len(L) * dt_net
    S_a = filtered_population_activity(
        SimpleNamespace(t=ts[ids < half] * second), half, 5e-3, dt_net, t_end)
    S_b = filtered_population_activity(
        SimpleNamespace(t=ts[ids >= half] * second), half, 5e-3, dt_net, t_end)
    f_net, C_halves = coherence(S_a[k0:], S_b[k0:], dt_net, segment_length=0.1)
    print(f"Brunel, two halves: C = "
          f"{C_halves[np.argmin(abs(f_net - 100))]:.2f} at 100 Hz, "
          f"{C_halves[np.argmin(abs(f_net - 400))]:.2f} at 400 Hz")
    assert np.all((C_halves >= 0) & (C_halves <= 1 + 1e-12))


# --- Figure ---------------------------------------------------------------

def plot_pair(ax, x, y, dt, title, window=0.1):
    n = int(window / dt)
    ts = np.arange(n) * dt * 1e3
    ax.plot(ts, x[:n], label='x')
    ax.plot(ts, y[:n] - 2 * np.std(y[:n]) - 2 * np.std(x[:n]), label='y')
    ax.set_title(title, loc='left')
    ax.set_yticks([])
    ax.set_xlabel('time (ms)')
    ax.legend(loc='upper right', fontsize=8)


def plot_coherence(ax, f, C, expected=None, f_max=500):
    keep = f <= f_max
    ax.plot(f[keep], C[keep], color='k')
    if expected is not None:
        ax.axhline(expected, color='tab:red', ls='--', label='expected')
        ax.legend(loc='upper right', fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title('coherence $C_{xy}(f)$', loc='left')
    ax.set_xlabel('frequency (Hz)')


rows = 5 if RUN_NETWORK else 3
fig, axes = plt.subplots(rows, 2, figsize=(11, 2.4 * rows),
                         gridspec_kw=dict(width_ratios=[2, 1]))
plot_pair(axes[0, 0], x_shared, y_shared, DT, 'Shared signal + noise')
plot_coherence(axes[0, 1], f, C_shared, 0.25)
plot_pair(axes[1, 0], x_copy, y_copy, DT, 'y = 3 x(t − 5 ms)')
plot_coherence(axes[1, 1], f, C_copy, 1)
plot_pair(axes[2, 0], x_ind, y_ind, DT, 'Independent signals')
plot_coherence(axes[2, 1], f, C_ind, 1 / K)
if RUN_NETWORK:
    show = slice(k0, k0 + int(0.05 / dt_net))
    plot_pair(axes[3, 0], L[show], rate_E[show], dt_net,
              'Brunel: proxy L(t) (x) vs E rate (y), ≈1 by construction',
              window=0.05)
    plot_coherence(axes[3, 1], f_net, C_rate)
    plot_pair(axes[4, 0], S_a[show], S_b[show], dt_net,
              'Brunel: filtered spikes of two disjoint halves of E',
              window=0.05)
    plot_coherence(axes[4, 1], f_net, C_halves)

fig.tight_layout()
out = os.path.join(ROOT, 'tests', 'output', 'coherence_tests.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150)
print(f"all checks passed, figure saved to {out}")
