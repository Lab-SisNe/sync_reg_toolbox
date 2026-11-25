# Figure: spike-spike phase consistency between pairs of neurons in the SR,
# AI and SI anchor regimes (REGIMES of network/run_brunel.py, D = 2 ms),
# the companion of fig_ppc.py (same runs, window, band and colors).
#
# For a pair of neurons (i, j), PPC_ij is the mean of
# cos(theta_ik - theta_jl) over all pairs of one spike of i and one spike
# of j (measures/PPC.py, ppc_pair), where theta is the spike's phase in the
# population rate of the network WITHOUT i and j, r_{-i,-j}(t), band-passed
# in f_peak +- HALF_BAND. Its expected value is PLV_i PLV_j cos(phi_i -
# phi_j): it is high only when both neurons are locked AND at the same
# phase.
#
# (A) Distribution of PPC_ij over N_PAIRS random pairs of neurons (E and I).
# (B) PPC_ij against sqrt(PPC_i PPC_j), the value expected if both neurons
#     had the same preferred phase (diagonal); below it, they prefer
#     different phases.
# (C) Preferred phase phi_i (circular mean of theta) of the neurons
#     significantly locked (Rayleigh test at P_LOCK, as in fig_ppc.py);
#     dashed: uniform.
#
# Takes about 2 minutes (the SR pairs have ~300 spikes each).
#
# Run from the repository root:
#   python figures/fig_ppc_pairs.py
# Writes figures/output/Fig_ppc_pairs.pdf and .png.

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'output')      # the figures (PDF and PNG)

from fig_ppc import (COLORS, EDGE, F_RANGE, FONTSIZE, HALF_BAND, P_LOCK,
                     PHASE_BINS, SEGMENT, T_START, rayleigh_p, style)
from measures.PLV import population_signal
from measures.PPC import network_spike_phases, ppc_pairs, ppc_values
from measures.PSD import peak_frequency, psd
from network.grid import regime_run

N_PAIRS = 2000             # random pairs of neurons per regime
PAIR_SEED = 0
PPC_BINS = np.linspace(-0.3, 1.0, 66)


def analyse(name):
    result = regime_run(name)
    y, dt = population_signal(result)
    k0 = int(round(T_START / dt))
    f, S = psd(y[k0:], dt, SEGMENT)
    f_peak = peak_frequency(f, S, *F_RANGE)
    band = (f_peak - HALF_BAND, f_peak + HALF_BAND)
    N = result['NE'] + result['NI']

    # single neurons, as in fig_ppc.py
    idx, theta = network_spike_phases(result, band, t_start=T_START,
                                      edge=EDGE)
    M = np.bincount(idx, minlength=N)
    ppc_i = ppc_values(idx, theta, N)
    locked = rayleigh_p(ppc_i, M) < P_LOCK
    pref = np.angle(np.bincount(idx, np.cos(theta), N)
                    + 1j * np.bincount(idx, np.sin(theta), N))

    pairs, ppc_ij = ppc_pairs(result, band, n_pairs=N_PAIRS, seed=PAIR_SEED,
                              t_start=T_START, edge=EDGE)
    i, j = pairs.T
    expected = np.sqrt(np.clip(ppc_i[i], 0, None)
                       * np.clip(ppc_i[j], 0, None))
    ok = np.isfinite(ppc_ij)
    print(f"{name}: f_peak {f_peak:.0f} Hz, {ok.sum()} pairs, "
          f"PPC_ij median {np.median(ppc_ij[ok]):.3f}, "
          f"sqrt(PPC_i PPC_j) median {np.nanmedian(expected[ok]):.3f}, "
          f"PPC_ij > 0 in {np.mean(ppc_ij[ok] > 0):.0%}")
    return dict(f_peak=f_peak, ppc_ij=ppc_ij, expected=expected,
                pref=pref[locked])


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
    axA.set_ylabel('Probability density')
    axA.legend(frameon=False, fontsize=FONTSIZE, loc='upper right')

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
    axB.legend(frameon=False, fontsize=FONTSIZE, loc='upper left',
               markerscale=3)

    for name, d in data.items():
        axC.hist(d['pref'], bins=PHASE_BINS, density=True, histtype='step',
                 color=COLORS[name], lw=1, label=name)
    axC.axhline(1 / (2 * np.pi), color='0.6', lw=0.6, ls='--')   # uniform
    axC.set_yscale('log')
    axC.set_xlim(-np.pi, np.pi)
    axC.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    axC.set_xticklabels(['$-\\pi$', '$-\\pi/2$', '0', '$\\pi/2$', '$\\pi$'])
    axC.set_xlabel('Preferred phase $\\varphi_i$ (rad)')
    axC.set_ylabel('Density (locked neurons)')
    axC.legend(frameon=False, fontsize=FONTSIZE, loc='upper right')

    for ax, letter in zip((axA, axB, axC), 'ABC'):
        style(ax)
        ax.text(-0.2, 1.05, letter, transform=ax.transAxes,
                fontsize=10, fontweight='bold')
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    data = {name: analyse(name) for name in COLORS}
    fig = plot(data)
    for ext in ('pdf', 'png'):
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, f'Fig_ppc_pairs.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print('saved', path)
