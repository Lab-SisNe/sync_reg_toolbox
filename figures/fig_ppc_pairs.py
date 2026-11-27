# Figure: spike-spike phase consistency between pairs of neurons in the SR,
# AI and SI anchor regimes (REGIMES of network/run_brunel.py, D = 2 ms),
# the companion of fig_ppc.py (same runs, window, band and colors).
#
# For a pair of neurons (i, j), PPC_ij is the mean of
# cos(theta_ik - theta_jl) over all pairs of one spike of i and one spike
# of j (measures/PPC.py), where theta is the spike's phase in the population
# rate of the network without i and j, r_{-i,-j}(t), band-passed in
# f_peak +- HALF_BAND. Its expected value is PLV_i PLV_j cos(phi_i - phi_j):
# it is high only when both neurons are locked and at the same phase.
#
# (A) Distribution of PPC_ij over N_PAIRS random pairs of neurons (E and I).
# (B) PPC_ij against sqrt(PPC_i PPC_j), the value expected if both neurons
#     had the same preferred phase (diagonal); below it, they prefer
#     different phases.
# (C) Preferred phase phi_i (circular mean of theta) of the neurons
#     significantly locked (Rayleigh test at P_LOCK, as in fig_ppc.py);
#     dashed: uniform.
#
# Run from the repository root:
#   python figures/fig_ppc_pairs.py
# Writes figures/output/Fig_ppc_pairs.svg and .pdf.

import matplotlib.pyplot as plt
import numpy as np

from fig_ppc import (P_LOCK, PHASE_BINS, PHASE_TICKS, REGIMES_SHOWN,
                     rayleigh_p, spike_phases)
from measures.PPC import ppc_pairs, ppc_values
from settings import (COLORS, EDGE, SEED, T_START, panel_labels, phase_band,
                      save, simulate, style)

N_PAIRS = 2000             # random pairs of neurons per regime
PPC_BINS = np.linspace(-0.3, 1.0, 66)


def analyse(name):
    data = simulate(name)
    f_peak, band = phase_band(data)

    # single neurons, as in fig_ppc.py
    idx, theta, N = spike_phases(data, band)
    M = np.bincount(idx, minlength=N)
    ppc_i = ppc_values(idx, theta, N)
    locked = rayleigh_p(ppc_i, M) < P_LOCK
    pref = np.angle(np.bincount(idx, np.cos(theta), N)
                    + 1j * np.bincount(idx, np.sin(theta), N))

    pairs, ppc_ij = ppc_pairs(data['trains_E'] + data['trains_I'], data['dt'],
                              T_START, data['t_end'], band, n_pairs=N_PAIRS,
                              seed=SEED, edge=EDGE)
    i, j = pairs.T
    expected = np.sqrt(np.clip(ppc_i[i], 0, None)
                       * np.clip(ppc_i[j], 0, None))
    ok = np.isfinite(ppc_ij)
    print(f"{name}: f_peak {f_peak:.0f} Hz, {ok.sum()} pairs, "
          f"PPC_ij median {np.median(ppc_ij[ok]):.3f}, "
          f"sqrt(PPC_i PPC_j) median {np.nanmedian(expected[ok]):.3f}")
    return dict(ppc_ij=ppc_ij, expected=expected, pref=pref[locked])


def plot(data):
    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(9.0, 2.8))

    for name, d in data.items():
        c = COLORS[name]
        x = d['ppc_ij'][np.isfinite(d['ppc_ij'])]
        axA.hist(x, bins=PPC_BINS, density=True, histtype='stepfilled',
                 color=c, alpha=0.3, lw=0)
        axA.hist(x, bins=PPC_BINS, density=True, histtype='step', color=c,
                 lw=1, label=f"{name}: median {np.median(x):.2f}")
    axA.axvline(0, color='0.6', lw=0.6, ls='--')
    axA.set_xlim(PPC_BINS[0], PPC_BINS[-1])
    axA.set_ylim(0, 1.35 * axA.get_ylim()[1])
    axA.set_xlabel('PPC$_{ij}$')
    axA.set_ylabel('probability density')
    axA.legend(frameon=False, loc='upper right')

    for name, d in data.items():
        ok = np.isfinite(d['ppc_ij']) & np.isfinite(d['expected'])
        axB.scatter(d['expected'][ok], d['ppc_ij'][ok], s=2,
                    color=COLORS[name], alpha=0.25, lw=0, rasterized=True,
                    label=name)
    axB.plot([0, 1], [0, 1], color='0.4', lw=0.6, ls='--',
             label='same preferred phase')
    axB.axhline(0, color='0.6', lw=0.6, ls=':')
    axB.set_xlim(0, 1.0)
    axB.set_ylim(PPC_BINS[0], 1.0)
    axB.set_xlabel('$\\sqrt{\\mathrm{PPC}_i\\,\\mathrm{PPC}_j}$')
    axB.set_ylabel('PPC$_{ij}$')
    axB.legend(frameon=False, loc='upper left', markerscale=3)

    for name, d in data.items():
        axC.hist(d['pref'], bins=PHASE_BINS, density=True, histtype='step',
                 color=COLORS[name], lw=1, label=name)
    axC.axhline(1 / (2 * np.pi), color='0.6', lw=0.6, ls='--')   # uniform
    axC.set_yscale('log')
    axC.set_xlim(-np.pi, np.pi)
    axC.set_xticks(*PHASE_TICKS)
    axC.set_xlabel('preferred phase $\\varphi_i$ (rad)')
    axC.set_ylabel('density (locked neurons)')
    axC.legend(frameon=False, loc='upper right')

    for ax in (axA, axB, axC):
        style(ax)
    fig.tight_layout()
    panel_labels(fig, (axA, axB, axC), 'ABC')
    return fig


if __name__ == '__main__':
    save(plot({name: analyse(name) for name in REGIMES_SHOWN}),
         'Fig_ppc_pairs')
