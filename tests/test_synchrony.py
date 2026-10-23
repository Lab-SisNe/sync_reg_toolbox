# Simple examples of measures/synchrony.py on well-known cases with known
# answers, and a figure of the synchrony index chi against the kernel width
# h for each case and for the regimes of the Brunel network.
#
# What the cases show: with sigma the spike-time jitter and P the period of
# the population rhythm, chi is meaningful for sigma << h << P. There,
# chi^2 ~ nu / f_pop, the fraction of population cycles in which a cell
# fires (nu its rate, f_pop = 1/P), plus 1/N for N independent cells:
#   - independent or asynchronous cells          chi ~ 1/sqrt(N)
#   - one cluster, every cell in every cycle      chi ~ 1
#   - every cell in a fraction p of the cycles    chi ~ sqrt(p)
#   - k clusters firing in turn                   chi ~ 1/sqrt(k)
# So a strongly synchronous network can have a low chi when its cells skip
# cycles (sparse synchrony) or split into clusters.
#
# Run from the repository root:
#   python tests/test_synchrony.py

import os
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import second

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from measures.synchrony import synchrony_index, synchrony_index_monitor, \
    synchrony_index_signals

RUN_NETWORK = True          # set to False to skip the Brunel simulations

DT = 1e-4                   # s, time step of the example spike trains
T = 5.0                     # s, duration
N = 200                     # cells
F = 20.0                    # Hz, population rhythm of the synchronous cases
JITTER = 0.2e-3             # s, spike-time jitter around each cycle
P_SPARSE = 0.25             # fraction of cycles joined in the sparse case
H = [0.2e-3, 0.5e-3, 1e-3, 2e-3, 5e-3, 10e-3, 20e-3, 50e-3]   # s, kernels
rng = np.random.default_rng(0)


def spike_monitor(trains):
    """Turn a list of spike-time arrays (s) into an object like a Brian
    SpikeMonitor (.i, .t and the time step .clock.dt)."""
    trains = [np.round(np.sort(ts[(ts >= 0) & (ts < T)]) / DT) * DT
              for ts in trains]
    i = np.concatenate([np.full(len(ts), n) for n, ts in enumerate(trains)])
    return SimpleNamespace(i=i, t=np.concatenate(trains) * second,
                           clock=SimpleNamespace(dt=DT * second))


def jittered(times):
    return times + JITTER * rng.standard_normal(times.size)


# --- 1. Continuous signals: chi = 1 if identical, 1/sqrt(N) if independent

s = rng.standard_normal(5000)
assert np.isclose(synchrony_index_signals(np.tile(s, (50, 1))), 1)
chi_ind = synchrony_index_signals(rng.standard_normal((100, 5000)))
print(f"100 independent signals: chi = {chi_ind:.3f} (1/sqrt(N) = 0.100)")
assert abs(chi_ind - 0.1) < 0.01


# --- 2. Well-known spiking cases ------------------------------------------

cycles = np.arange(0.5 / F, T, 1 / F)          # times of the population rhythm
cases = [
    ('Independent Poisson cells (20 Hz)',
     [rng.uniform(0, T, rng.poisson(20 * T)) for _ in range(N)],
     1 / np.sqrt(N)),
    ('Regular cells, random phases (asynchronous regular)',
     [jittered(np.arange(rng.uniform(0, 1 / F), T, 1 / F)) for _ in range(N)],
     1 / np.sqrt(N)),
    ('One cluster: every cell fires in every cycle',
     [jittered(cycles) for _ in range(N)],
     1.0),
    (f'Sparse: each cell fires in {P_SPARSE:.0%} of the cycles',
     [jittered(cycles[rng.random(cycles.size) < P_SPARSE]) for _ in range(N)],
     np.sqrt(P_SPARSE + (1 - P_SPARSE) / N)),
    ('Two clusters firing in antiphase',
     [jittered(cycles + (0.5 / F if n % 2 else 0)) for n in range(N)],
     np.sqrt(0.5)),
]

results = []
for title, trains, theory in cases:
    cells = spike_monitor(trains)
    chi = np.array([synchrony_index_monitor(cells, N, h, 0, T, block=50)
                    for h in H])
    results.append((title, cells, chi, theory))
    # inside the window jitter << h << period (h = 1 ms here)
    print(f"{title:55s} chi(h = 1 ms) = {chi[2]:.2f} (theory {theory:.2f})")
    assert abs(chi[2] - theory) < 0.06


# --- 3. Brunel network: chi vs h, and the participation bound -------------

if RUN_NETWORK:
    from brian2 import Hz
    from measures.PSD import peak_frequency, psd
    from network.run_brunel import REGIMES, run_brunel

    T_START = 0.2
    H_NET = [0.2e-3, 0.5e-3, 1e-3, 2e-3, 5e-3, 20e-3]
    network = {}
    for name in REGIMES:
        result = run_brunel(**REGIMES[name])
        chi_E = np.array([synchrony_index(result, h, t_start=T_START)[0]
                          for h in H_NET])
        # participation bound sqrt(nu / f_pop): nu the mean E rate, f_pop
        # the population rhythm (PSD peak of the E rate, up to Nyquist)
        rate = np.asarray(result['rateE'].rate / Hz)
        dt = float(result['rateE'].clock.dt / second)
        rate = rate[int(T_START / dt):]
        f, S = psd(rate, dt, segment_length=0.4)
        f_pop = peak_frequency(f, S, 1, 0.5 / dt)
        bound = np.sqrt(min(1, rate.mean() / f_pop))
        network[name] = (chi_E, bound)
        print(f"{name:8s} rate {rate.mean():5.1f} Hz, rhythm {f_pop:5.1f} Hz,"
              f" bound sqrt(nu/f) = {bound:.2f}, max chi_E = {chi_E.max():.2f}"
              f" (h = {H_NET[np.argmax(chi_E)] * 1e3:g} ms)")


# --- Figure ---------------------------------------------------------------

rows = len(results) + (1 if RUN_NETWORK else 0)
fig, axes = plt.subplots(rows, 2, figsize=(11, 2.6 * rows),
                         gridspec_kw=dict(width_ratios=[1.2, 1]))
for k, ((ax_raster, ax_chi), (title, cells, chi, theory)) in enumerate(
        zip(axes, results)):
    ts = np.asarray(cells.t / second)
    ids = np.asarray(cells.i)
    keep = (ids < 40) & (ts >= 1.0) & (ts < 1.15)
    ax_raster.plot((ts[keep] - 1.0) * 1e3, ids[keep], '|', color='k', ms=3)
    ax_raster.set_title(title, loc='left', fontsize=10)
    ax_raster.set_xlabel('time (ms)')
    ax_raster.set_ylabel('cell')

    ax_chi.semilogx(np.array(H) * 1e3, chi, 'o-', color='k', label='χ')
    ax_chi.axhline(theory, color='tab:red', ls='--',
                   label=f'theory {theory:.2f}')
    ax_chi.axhline(1 / np.sqrt(N), color='0.6', ls=':', label='1/√N')
    for x, label in [(JITTER, 'jitter'), (1 / F, 'period')]:
        ax_chi.axvline(x * 1e3, color='tab:blue', lw=0.8, alpha=0.6)
        ax_chi.text(x * 1e3, 1.02, label, ha='center', fontsize=7,
                    color='tab:blue')
    ax_chi.set_ylim(0, 1.1)
    ax_chi.set_xlabel('kernel width h (ms)')
    ax_chi.set_ylabel('χ')
    if k == 0:                          # same legend for all cases
        ax_chi.legend(fontsize=7, loc='upper center', ncol=3)

if RUN_NETWORK:
    ax_cmp, ax_net = axes[-1]
    for name, (chi_E, bound) in network.items():
        line, = ax_net.semilogx(np.array(H_NET) * 1e3, chi_E, 'o-', label=name)
        ax_net.axhline(bound, color=line.get_color(), ls='--', lw=0.8)
        ax_cmp.plot(bound, chi_E.max(), 'o', color=line.get_color(), ms=8)
        ax_cmp.annotate(name, (bound, chi_E.max()), xytext=(6, -3),
                        textcoords='offset points', fontsize=8)
    ax_net.set_ylim(0, 1.1)
    ax_net.set_xlabel('kernel width h (ms)')
    ax_net.set_ylabel('χ (E cells)')
    ax_net.set_title('Brunel regimes (dashed: √(ν / f_pop))', loc='left',
                     fontsize=10)
    ax_net.legend(fontsize=7, loc='upper right')
    ax_cmp.plot([0, 1], [0, 1], color='0.6', ls=':')
    ax_cmp.set_xlim(0, 1)
    ax_cmp.set_ylim(0, 1)
    ax_cmp.set_xlabel('participation bound √(ν / f_pop)')
    ax_cmp.set_ylabel('largest χ over h')
    ax_cmp.set_title('Brunel regimes: χ vs participation bound', loc='left',
                     fontsize=10)

fig.tight_layout()
out = os.path.join(ROOT, 'tests', 'output', 'synchrony_tests.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150)
print(f"all checks passed, figure saved to {out}")
