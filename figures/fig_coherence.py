# Figure: coherence and phase relationships between two disjoint groups of n
# excitatory neurons, in the AI and SI reference simulations of the Brunel
# network (REGIMES of sync_reg_toolbox/network/run_brunel.py, D = 2 ms).
#
# The groups are drawn from the recorded spikes of the whole network: the first
# n and the next n neurons of a random permutation of the excitatory neurons.
# Each group gives a filtered population activity L(t): its spikes convolved
# with a unit-area exponential kernel of time constant TAU_E, sampled every BIN
# (sync_reg_toolbox.measures.LFP.filtered_population_activity), from T_START
# on. f_peak is the dominant frequency of the whole-network rate of the SI
# regime, and phases are taken in f_peak +- 20% (PHASE_BAND of settings), with
# EDGE dropped at each end of the phase series. Time-shifted control: L_2
# circularly shifted by half the recording, which keeps the statistics of each
# signal but breaks their alignment in time.
#
# (A) C_12(f_peak) for n in SIZES: mean +- SD over N_DRAWS random pairs of
#     groups. Dotted: time-shifted control.
# (B) Peak of the probability density of phi_1 - phi_2, same pairs.
#     Dashed: uniform density 1/(2 pi).
# (C) Coherence C_12(f) for n in SIZES_CD. Dotted: time-shifted control
#     for the largest groups. Shaded: the phase band.
# (D) Probability density of phi_1 - phi_2 for n in SIZES_CD.
#
# Run from the repository root:
#   python figures/fig_coherence.py
# Writes figures/output/Fig_coherence.svg and .pdf.

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from sync_reg_toolbox.measures.LFP import filtered_population_activity
from sync_reg_toolbox.measures.PLV import instantaneous_phase, plv_pair
from sync_reg_toolbox.measures.coherence import coherence
from settings import (COLORS, EDGE, SEED, SEGMENT, T_START, panel_labels,
                      phase_band, save, simulate, style)

REGIMES_SHOWN = ('AI', 'SI')
BIN = 1e-3                 # s, sampling step of L_1, L_2
TAU_E = 5e-3               # s, exponential kernel
F_MAX = 200                # Hz, upper limit of panel C
PHASE_BINS = np.linspace(-np.pi, np.pi, 73)   # rad, histograms of B and D
SIZES = (10, 50, 500, 5000)                    # neurons per group (A, B)
SIZES_CD = {10: 0.4, 5000: 1.0}                # n of C, D: color intensity
N_DRAWS = 20               # random pairs of groups per size (A, B)


def shade(color, s):
    """color mixed with white, s = 1 full color, s = 0 white."""
    return tuple(1 - s * (1 - c) for c in to_rgb(color))


def disjoint_pair(perm, n):
    """Groups 1 and 2: the first n and the next n neurons of perm."""
    if 2 * n > len(perm):
        raise ValueError(f"two disjoint groups of {n} neurons need {2 * n} "
                         f"neurons, the population has {len(perm)}")
    return perm[:n], perm[n:2 * n]


def activity(data, group):
    """Filtered activity L(t) (Hz, one sample per BIN from T_START) of the
    E neurons in group."""
    trains = [data['trains_E'][k] for k in group]
    L = filtered_population_activity(trains, TAU_E, BIN, data['t_end'])
    return L[int(round(T_START / BIN)):]


def phases(L, band):
    edge = int(round(EDGE / BIN))
    return instantaneous_phase(L, BIN, band)[edge:-edge]


def phase_difference(phi1, phi2):
    return np.angle(np.exp(1j * (phi1 - phi2)))          # wrapped to (-pi, pi]


def peak_density(dphi):
    """Largest value of the probability density of dphi on PHASE_BINS."""
    return np.histogram(dphi, bins=PHASE_BINS, density=True)[0].max()


def analyse(data, n, band):
    """Coherence (and its time-shifted control) and phase differences in
    band between two disjoint random groups of n E neurons."""
    perm = np.random.default_rng(SEED).permutation(len(data['trains_E']))
    L1, L2 = (activity(data, g) for g in disjoint_pair(perm, n))
    f, C = coherence(L1, L2, BIN, SEGMENT)
    _, C_shift = coherence(L1, np.roll(L2, len(L2) // 2), BIN, SEGMENT)
    phi1, phi2 = phases(L1, band), phases(L2, band)
    return dict(f=f, C=C, C_shift=C_shift, dphi=phase_difference(phi1, phi2),
                plv=plv_pair(phi1, phi2))


def analyse_sizes(data, f_peak, band):
    """C_12(f_peak), peak density of the phase differences and PLV in band
    between two disjoint random groups of n E neurons, and their
    time-shifted controls, for each n in SIZES and N_DRAWS draws: arrays of
    shape (len(SIZES), N_DRAWS)."""
    rng = np.random.default_rng(SEED)
    out = {k + s: np.full((len(SIZES), N_DRAWS), np.nan)
           for k in ('C', 'peak', 'plv') for s in ('', '_shift')}
    for a, n in enumerate(SIZES):
        for b in range(N_DRAWS):
            perm = rng.permutation(len(data['trains_E']))
            L1, L2 = (activity(data, g) for g in disjoint_pair(perm, n))
            phi1 = phases(L1, band)
            for s, L in (('', L2), ('_shift', np.roll(L2, len(L2) // 2))):
                f, C = coherence(L1, L, BIN, SEGMENT)
                phi2 = phases(L, band)
                out['C' + s][a, b] = C[np.argmin(np.abs(f - f_peak))]
                out['peak' + s][a, b] = peak_density(
                    phase_difference(phi1, phi2))
                out['plv' + s][a, b] = plv_pair(phi1, phi2)
    return out


def plot(results, f_peak, band):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))
    (axA, axB), (axC, axD) = axes
    n_max = max(SIZES_CD)
    band_label = f'{band[0]:.0f}-{band[1]:.0f} Hz'

    # A, B: summaries against the group size
    for ax, key, ylabel, title in (
            (axA, 'C', '$C_{12}(f_{peak})$', f'Coherence at {f_peak:.0f} Hz'),
            (axB, 'peak', 'Peak probability density',
             f'Phase differences, {band_label}')):
        for name in REGIMES_SHOWN:
            s, color = results[name]['sizes'], COLORS[name]
            ax.errorbar(SIZES, np.nanmean(s[key], axis=1),
                        yerr=np.nanstd(s[key], axis=1), color=color, lw=1,
                        marker='o', ms=3, capsize=2, label=name)
            ax.plot(SIZES, np.nanmean(s[key + '_shift'], axis=1), color=color,
                    lw=0.6, ls=':', marker='o', ms=2, mfc='none')
        ax.set_xscale('log')
        ax.set_xticks(SIZES, [str(n) for n in SIZES])
        ax.minorticks_off()
        ax.set_title(title)
        ax.set_xlabel('Neurons per group $n$')
        ax.set_ylabel(ylabel)
    axA.plot([], [], color='0.4', lw=0.6, ls=':', label='Time-shifted control')
    axA.set_ylim(0, 1.02)
    axA.legend(frameon=False, loc='best')
    axB.axhline(1 / (2 * np.pi), color='0.6', lw=0.6, ls='--',
                label='Uniform')
    axB.set_ylim(bottom=0)
    axB.legend(frameon=False, loc='best')

    # C, D: spectra and distributions for two group sizes
    axC.axvspan(*band, color='0.9', lw=0, zorder=0)
    for name in REGIMES_SHOWN:
        for n, s in SIZES_CD.items():
            d = results[name]['groups'][n]
            color = shade(COLORS[name], s)
            sel = (d['f'] > 0) & (d['f'] <= F_MAX)
            axC.plot(d['f'][sel], d['C'][sel], color=color, lw=1,
                     label=f'{name}, $n$ = {n}')
            axD.hist(d['dphi'], bins=PHASE_BINS, density=True,
                     histtype='step', color=color, lw=1)
        d = results[name]['groups'][n_max]
        sel = (d['f'] > 0) & (d['f'] <= F_MAX)
        axC.plot(d['f'][sel], d['C_shift'][sel], color=COLORS[name], lw=0.6,
                 ls=':')
    axC.plot([], [], color='0.4', lw=0.6, ls=':',
             label=f'Time-shifted control, $n$ = {n_max}')
    axC.set_xlim(0, F_MAX)
    axC.set_ylim(0, 1.02)
    axC.set_title('Coherence between disjoint E groups')
    axC.set_xlabel('Frequency (Hz)')
    axC.set_ylabel('$C_{12}(f)$')
    axC.legend(frameon=False, loc='best')

    axD.axhline(1 / (2 * np.pi), color='0.6', lw=0.6, ls='--',
                label='Uniform')
    axD.set_xlim(-np.pi, np.pi)
    axD.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi],
                   ['$-\\pi$', '$-\\pi/2$', '0', '$\\pi/2$', '$\\pi$'])
    axD.set_title(f'Phase differences, {band_label}')
    axD.set_xlabel('$\\phi_1(t) - \\phi_2(t)$ (rad)')
    axD.set_ylabel('Probability density')
    axD.legend(frameon=False, loc='upper right')

    for ax in axes.ravel():
        style(ax)
    fig.tight_layout()
    panel_labels(fig, axes.ravel(), 'ABCD')
    return fig


if __name__ == '__main__':
    runs = {name: simulate(name) for name in REGIMES_SHOWN}
    f_peak, band = phase_band(runs['SI'])
    print(f'SI f_peak {f_peak:.1f} Hz, band {band[0]:.1f}-{band[1]:.1f} Hz')
    results = {name: dict(groups={n: analyse(data, n, band)
                                  for n in SIZES_CD},
                          sizes=analyse_sizes(data, f_peak, band))
               for name, data in runs.items()}
    for name, res in results.items():
        for n, d in res['groups'].items():
            sel = (d['f'] >= band[0]) & (d['f'] <= band[1])
            print(f"{name}, n = {n:4d}: PLV {d['plv']:.3f}, "
                  f"C in band {d['C'][sel].mean():.2f} "
                  f"(control {d['C_shift'][sel].mean():.2f})")
    save(plot(results, f_peak, band), 'Fig_coherence')
