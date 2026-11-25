# Figure: spike-to-population phase locking in the SR, AI and SI anchor
# regimes
# (REGIMES of network/run_brunel.py, D = 2 ms), measured by the pairwise
# phase consistency PPC (Vinck et al. 2010, measures/PPC.py).
#
# Each regime is its run of the grid of D = 2 ms (network/grid.py
# regime_run). For every neuron i (E and I together), the phase of each of
# its spikes is the Hilbert phase of the population rate of the OTHER
# neurons, r_{-i}(t), band-passed in a narrow band f_peak +- HALF_BAND
# around the peak of the PSD of r(t) (0 = peak of the filtered rate).
#
# (A) PSD of r(t) (Welch, SEGMENT); shaded: the band of each regime. SR is a
#     control: its rhythm, of period about D (~476 Hz), is above the
#     neurons' rate (each fires every other cycle, in one of two clusters),
#     so a band at the subharmonic (~240 Hz) would split the clusters
#     and give a low PPC; at f_peak the PPC is close to 1.
# (B) Phase histogram of all the spikes of the network.
# (C) Distribution across neurons of PPC_i (0 without locking: the PPC
#     has no bias). Legend: fraction of neurons significantly locked,
#     Rayleigh test at P_LOCK, with Rayleigh Z = R^2/M = 1 + (M-1) PPC.
# (D) PPC_i against the ISI CV of the same neuron (grey: not significantly
#     locked): neurons can fire irregularly (CV close to 1) and still be
#     locked to the rhythm.
#
# Run from the repository root:
#   python figures/fig_ppc.py
# Writes figures/output/Fig_ppc.pdf and .png.

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'output')      # the figures (PDF and PNG)

from measures.ISI_CV import isi_cv
from measures.PLV import population_signal
from measures.PPC import network_spike_phases, ppc_values
from measures.PSD import peak_frequency, psd
from network.grid import regime_run

FONTSIZE = 8
plt.rcParams.update({'font.size': FONTSIZE, 'axes.labelsize': FONTSIZE,
                     'xtick.labelsize': FONTSIZE, 'ytick.labelsize': FONTSIZE})

T_START = 0.5              # s, initial transient left out of the analysis
SEGMENT = 0.25             # s, Welch segment of the PSD
F_RANGE = (20, 600)        # Hz, where f_peak is looked for (SR: ~476 Hz)
HALF_BAND = 10.0           # Hz, band f_peak +- HALF_BAND
EDGE = 0.1                 # s, spikes this close to either end are not used
P_LOCK = 0.05              # significance of the Rayleigh test
COLORS = {'SR': 'k', 'AI': 'C0', 'SI': 'C3'}            # as grid_gradient.py and fig4_isi_measures.py
PHASE_BINS = np.linspace(-np.pi, np.pi, 37)
PPC_BINS = np.linspace(-0.2, 1.0, 61)


def style(ax):
    for spine in ('right', 'top'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE)


def rayleigh_p(ppc_i, M):
    """p-value of the Rayleigh test of uniformity of M spike phases, from
    their PPC: R^2 = M + M (M - 1) PPC, with Zar's (1999) correction."""
    M = np.asarray(M, dtype=float)
    R2 = M + M * (M - 1) * ppc_i
    with np.errstate(invalid='ignore'):
        return np.minimum(1, np.exp(np.sqrt(1 + 4 * M + 4 * (M ** 2 - R2))
                                    - (1 + 2 * M)))


def analyse(name):
    result = regime_run(name)
    y, dt = population_signal(result)
    k0 = int(round(T_START / dt))
    f, S = psd(y[k0:], dt, SEGMENT)
    f_peak = peak_frequency(f, S, *F_RANGE)
    band = (f_peak - HALF_BAND, f_peak + HALF_BAND)

    N = result['NE'] + result['NI']
    idx, theta = network_spike_phases(result, band, t_start=T_START,
                                      edge=EDGE)
    M = np.bincount(idx, minlength=N)
    ppc_i = ppc_values(idx, theta, N)
    cv = np.concatenate(isi_cv(result, t_start=T_START))
    d = dict(f=f, S=S, f_peak=f_peak, band=band, theta=theta, ppc=ppc_i,
             locked=rayleigh_p(ppc_i, M) < P_LOCK, cv=cv, M=M,
             rate=y[k0:].mean())
    n_ok = np.isfinite(ppc_i).sum()
    print(f"{name}: rate {d['rate']:.1f} Hz, f_peak {f_peak:.0f} Hz, "
          f"spikes/neuron {np.median(M):.0f}, "
          f"PPC median {np.nanmedian(ppc_i):.3f}, "
          f"locked {d['locked'].sum() / n_ok:.0%} of {n_ok} neurons, "
          f"CV median {np.nanmedian(cv):.2f}")
    return d


def plot(data):
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.8))
    axA, axB, axC, axD = axes.ravel()

    for name, d in data.items():
        c = COLORS[name]
        sel = (d['f'] > 0) & (d['f'] <= F_RANGE[1])
        axA.semilogy(d['f'][sel], d['S'][sel], color=c, lw=1,
                     label=f"{name}: $f_{{peak}}$ = {d['f_peak']:.0f} Hz")
        axA.axvspan(*d['band'], color=c, alpha=0.15, lw=0)
    axA.set_xlim(0, F_RANGE[1])
    axA.set_xlabel('Frequency (Hz)')
    axA.set_ylabel('PSD of r(t) (Hz$^2$/Hz)')
    axA.legend(frameon=False, fontsize=FONTSIZE)

    for name, d in data.items():
        axB.hist(d['theta'], bins=PHASE_BINS, density=True, histtype='step',
                 color=COLORS[name], lw=1, label=name)
    axB.axhline(1 / (2 * np.pi), color='0.6', lw=0.6, ls='--',
                label='uniform')
    axB.set_xlim(-np.pi, np.pi)
    axB.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    axB.set_xticklabels(['$-\\pi$', '$-\\pi/2$', '0', '$\\pi/2$', '$\\pi$'])
    axB.set_xlabel('Spike phase in $r_{-i}(t)$ (rad)')
    axB.set_ylabel('Probability density')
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
                         xytext=(x - 0.9, 2.05 * top), fontsize=FONTSIZE - 1,
                         ha='right', va='center',
                         arrowprops=dict(arrowstyle='->', lw=0.6))
    axB.legend(frameon=False, fontsize=FONTSIZE, loc='upper right')

    for name, d in data.items():
        c = COLORS[name]
        x = d['ppc'][np.isfinite(d['ppc'])]
        axC.hist(x, bins=PPC_BINS, density=True, histtype='stepfilled',
                 color=c, alpha=0.3, lw=0)
        axC.hist(x, bins=PPC_BINS, density=True, histtype='step', color=c,
                 lw=1, label=f"{name}: median {np.median(x):.2f}, "
                             f"{d['locked'].sum() / x.size:.0%} locked")
    axC.axvline(0, color='0.6', lw=0.6, ls='--')
    axC.set_xlim(PPC_BINS[0], PPC_BINS[-1])
    axC.set_ylim(0, 1.4 * axC.get_ylim()[1])     # room for the legend
    axC.set_xlabel('PPC$_i$')
    axC.set_ylabel('Probability density')
    axC.legend(frameon=False, fontsize=FONTSIZE, loc='upper right')

    for name, d in data.items():
        ok = np.isfinite(d['ppc']) & np.isfinite(d['cv'])
        for sel, color in ((ok & ~d['locked'], '0.6'),
                           (ok & d['locked'], COLORS[name])):
            axD.scatter(d['cv'][sel], d['ppc'][sel], s=1, color=color,
                        alpha=0.15, lw=0, rasterized=True)
        axD.plot(np.median(d['cv'][ok]), np.median(d['ppc'][ok]), 'o',
                 color=COLORS[name], mec='w', mew=0.8, ms=6,
                 label=f'{name} (median)')
    axD.scatter([], [], s=6, color='0.6', label=f'not locked (p > {P_LOCK:g})')
    axD.axvline(1, color='0.6', lw=0.6, ls='--')
    axD.text(1.02, 0.02, 'Poisson', transform=axD.get_xaxis_transform(),
             fontsize=FONTSIZE - 1, color='0.4', va='bottom')
    axD.set_xlim(0, 1.6)
    axD.set_ylim(PPC_BINS[0], 1.05)
    axD.set_xlabel('ISI CV')
    axD.set_ylabel('PPC$_i$')
    axD.legend(frameon=False, fontsize=FONTSIZE, loc='upper right',
               markerscale=0.8)

    for ax, letter in zip(axes.ravel(), 'ABCD'):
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
        path = os.path.join(OUT_DIR, f'Fig_ppc.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print('saved', path)
