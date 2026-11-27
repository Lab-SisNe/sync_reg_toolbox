# Figure: spike-to-population phase locking in the SR, AI and SI anchor
# regimes (REGIMES of network/run_brunel.py, D = 2 ms), measured by the
# pairwise phase consistency PPC (Vinck et al. 2010, measures/PPC.py).
#
# For every neuron i (E and I together), the phase of each of its spikes is
# the Hilbert phase of the population rate of the other neurons, r_{-i}(t),
# band-passed in f_peak +- HALF_BAND around the peak of the PSD of the rate
# r(t) (settings; 0 = peak of the filtered rate).
#
# (A) PSD of r(t); shaded: the band of each regime. SR is a control: its
#     rhythm, of period about D, is faster than the neurons fire (each fires
#     every other cycle, in one of two clusters), so a band at the
#     subharmonic would split the clusters and give a low PPC; at f_peak the
#     PPC is close to 1.
# (B) Phase histogram of all the spikes of the network.
# (C) Distribution across neurons of PPC_i (0 without locking: the PPC has
#     no bias). Legend: median and, in parentheses, fraction of neurons
#     significantly locked, Rayleigh test at P_LOCK, with Rayleigh
#     Z = R^2/M = 1 + (M - 1) PPC.
# (D) PPC_i against the ISI CV of the same neuron (grey: not significantly
#     locked): neurons can fire irregularly (CV close to 1) and still be
#     locked to the rhythm.
# (E) Spike-spike PPC_ij of N_PAIRS random pairs of neurons (measures/PPC.py:
#     mean of cos(theta_ik - theta_jl) over all pairs of one spike of i and
#     one of j, phases in r_{-i,-j}(t)) against sqrt(PPC_i PPC_j), the value
#     expected if both neurons had the same preferred phase (diagonal).
#
# Run from the repository root:
#   python figures/fig_ppc.py
# Writes figures/output/Fig_ppc.svg and .pdf.

import matplotlib.pyplot as plt
import numpy as np

from measures.ISI_CV import isi_cv_population
from measures.PPC import ppc_pairs, ppc_values, spike_phases_population
from settings import (COLORS, EDGE, FONTSIZE, N_PAIRS, SEED, T_START,
                      network_psd, panel_labels, phase_band, save, simulate,
                      style)

REGIMES_SHOWN = ('SR', 'AI', 'SI')
F_MAX = 600                # Hz, upper limit of panel A
P_LOCK = 0.05              # significance of the Rayleigh test
PHASE_BINS = np.linspace(-np.pi, np.pi, 37)
PPC_BINS = np.linspace(-0.2, 1.0, 61)
PHASE_TICKS = ([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi],
               ['$-\\pi$', '$-\\pi/2$', '0', '$\\pi/2$', '$\\pi$'])


def rayleigh_p(ppc_i, M):
    """p-value of the Rayleigh test of uniformity of M spike phases, from
    their PPC: R^2 = M + M (M - 1) PPC, with Zar's (1999) correction."""
    M = np.asarray(M, dtype=float)
    R2 = M + M * (M - 1) * ppc_i
    with np.errstate(invalid='ignore'):
        return np.minimum(1, np.exp(np.sqrt(1 + 4 * M + 4 * (M ** 2 - R2))
                                    - (1 + 2 * M)))


def spike_phases(data, band):
    """Neuron index (E then I) and phase of every spike after T_START, and
    the number of neurons."""
    trains = data['trains_E'] + data['trains_I']
    idx, theta = spike_phases_population(trains, data['dt'], T_START,
                                         data['t_end'], band, edge=EDGE)
    return idx, theta, len(trains)


def analyse(name):
    data = simulate(name)
    f, S = network_psd(data)
    f_peak, band = phase_band(data)
    idx, theta, N = spike_phases(data, band)
    M = np.bincount(idx, minlength=N)
    ppc_i = ppc_values(idx, theta, N)
    trains = data['trains_E'] + data['trains_I']
    cv = isi_cv_population(trains, T_START, dt=data['dt'])
    pairs, ppc_ij = ppc_pairs(trains, data['dt'], T_START, data['t_end'], band,
                              n_pairs=N_PAIRS, seed=SEED, edge=EDGE)
    i, j = pairs.T
    expected = np.sqrt(np.clip(ppc_i[i], 0, None) * np.clip(ppc_i[j], 0, None))
    d = dict(f=f, S=S, f_peak=f_peak, band=band, theta=theta, ppc=ppc_i,
             locked=rayleigh_p(ppc_i, M) < P_LOCK, cv=cv, ppc_ij=ppc_ij,
             expected=expected)
    n_ok = np.isfinite(ppc_i).sum()
    ok = np.isfinite(ppc_ij) & np.isfinite(expected)
    print(f"{name}: f_peak {f_peak:.0f} Hz, band {band[0]:.0f}-{band[1]:.0f} Hz, "
          f"spikes/neuron {np.median(M):.0f}, "
          f"PPC median {np.nanmedian(ppc_i):.3f}, "
          f"locked {d['locked'].sum() / n_ok:.0%} of {n_ok} neurons, "
          f"CV median {np.nanmedian(cv):.2f}, "
          f"PPC_ij median {np.median(ppc_ij[ok]):.3f} ({ok.sum()} pairs, "
          f"{np.mean(ppc_ij[ok] > 0):.0%} > 0), "
          f"sqrt(PPC_i PPC_j) median {np.median(expected[ok]):.3f}")
    return d


def plot(data):
    fig = plt.figure(figsize=(7.2, 4.8))
    grid = fig.add_gridspec(2, 6)
    axA, axB = fig.add_subplot(grid[0, :3]), fig.add_subplot(grid[0, 3:])
    axC, axD, axE = (fig.add_subplot(grid[1, 2 * k:2 * k + 2])
                     for k in range(3))
    axes = (axA, axB, axC, axD, axE)

    for name, d in data.items():
        c = COLORS[name]
        sel = (d['f'] > 0) & (d['f'] <= F_MAX)
        axA.semilogy(d['f'][sel], d['S'][sel], color=c, lw=1,
                     label=f"{name}: $f_{{peak}}$ = {d['f_peak']:.0f} Hz")
        axA.axvspan(*d['band'], color=c, alpha=0.15, lw=0)
    axA.set_xlim(0, F_MAX)
    axA.set_xlabel('frequency (Hz)')
    axA.set_ylabel('PSD of r(t) (Hz$^2$/Hz)')
    axA.legend(frameon=False)

    for name, d in data.items():
        axB.hist(d['theta'], bins=PHASE_BINS, density=True, histtype='step',
                 color=COLORS[name], lw=1, label=name)
    axB.axhline(1 / (2 * np.pi), color='0.6', lw=0.6, ls='--',
                label='uniform')
    axB.set_xlim(-np.pi, np.pi)
    axB.set_xticks(*PHASE_TICKS)
    axB.set_xlabel('spike phase in $r_{-i}(t)$ (rad)')
    axB.set_ylabel('probability density')
    # SR's sharp peak would flatten AI and SI: the axis is cut, its height
    # written next to it
    top = max(np.histogram(d['theta'], PHASE_BINS, density=True)[0].max()
              for name, d in data.items() if name != 'SR')
    axB.set_ylim(0, 2.2 * top)
    if 'SR' in data:
        h, _ = np.histogram(data['SR']['theta'], PHASE_BINS, density=True)
        k = np.argmax(h)
        if h[k] > 2.2 * top:
            x = 0.5 * (PHASE_BINS[k] + PHASE_BINS[k + 1])
            axB.annotate(f'SR: {h[k]:.1f}', (x, 2.2 * top),
                         xytext=(x - 0.9, 2.05 * top), ha='right',
                         va='center', arrowprops=dict(arrowstyle='->', lw=0.6))
    axB.legend(frameon=False, loc='upper right')

    for name, d in data.items():
        c = COLORS[name]
        x = d['ppc'][np.isfinite(d['ppc'])]
        axC.hist(x, bins=PPC_BINS, density=True, histtype='stepfilled',
                 color=c, alpha=0.3, lw=0)
        axC.hist(x, bins=PPC_BINS, density=True, histtype='step', color=c,
                 lw=1, label=f"{name}: {np.median(x):.2f} "
                             f"({d['locked'].sum() / x.size:.0%})")
    axC.axvline(0, color='0.6', lw=0.6, ls='--')
    axC.set_xlim(PPC_BINS[0], PPC_BINS[-1])
    axC.set_ylim(0, 1.15 * axC.get_ylim()[1])    # room for the legend
    axC.set_xlabel('PPC$_i$')
    axC.set_ylabel('probability density')
    axC.legend(frameon=False, loc='upper left', title='median (locked)',
               title_fontsize=FONTSIZE, alignment='left')

    for name, d in data.items():
        ok = np.isfinite(d['ppc']) & np.isfinite(d['cv'])
        for sel, color in ((ok & ~d['locked'], '0.6'),
                           (ok & d['locked'], COLORS[name])):
            axD.scatter(d['cv'][sel], d['ppc'][sel], s=1, color=color,
                        alpha=0.15, lw=0, rasterized=True)
        axD.plot(np.median(d['cv'][ok]), np.median(d['ppc'][ok]), 'o',
                 color=COLORS[name], mec='w', mew=0.8, ms=6)
    axD.plot([], [], 'o', color='0.3', mec='w', mew=0.8, ms=6, label='median')
    axD.scatter([], [], s=6, color='0.6', label=f'p > {P_LOCK:g}')
    axD.axvline(1, color='0.6', lw=0.6, ls='--')
    axD.text(1.02, 0.02, 'Poisson', transform=axD.get_xaxis_transform(),
             color='0.4', va='bottom')
    axD.set_xlim(0, 1.6)
    axD.set_ylim(PPC_BINS[0], 1.05)
    axD.set_xlabel('ISI CV')
    axD.set_ylabel('PPC$_i$')
    axD.legend(frameon=False, loc='upper right', markerscale=0.8)

    for name, d in data.items():
        ok = np.isfinite(d['ppc_ij']) & np.isfinite(d['expected'])
        axE.scatter(d['expected'][ok], d['ppc_ij'][ok], s=2,
                    color=COLORS[name], alpha=0.3, lw=0, rasterized=True)
    axE.plot([0, 1], [0, 1], color='0.4', lw=0.6, ls='--')
    axE.text(0.6, 0.48, 'same preferred\nphase', color='0.4', ha='left',
             va='top')
    axE.axhline(0, color='0.6', lw=0.6, ls=':')
    axE.set_xlim(0, 1.0)
    axE.set_ylim(PPC_BINS[0], 1.05)
    axE.set_xlabel('$\\sqrt{\\mathrm{PPC}_i\\,\\mathrm{PPC}_j}$')
    axE.set_ylabel('PPC$_{ij}$')

    for ax in axes:
        style(ax)
    fig.tight_layout()
    panel_labels(fig, axes, 'ABCDE')
    return fig


if __name__ == '__main__':
    save(plot({name: analyse(name) for name in REGIMES_SHOWN}), 'Fig_ppc')
