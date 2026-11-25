# Figure 9: coherence and phase relationships between two disjoint groups of
# n excitatory neurons, for the AI and SI regimes of the Brunel network
# (network/run_brunel.py, REGIMES).
#
# The network is simulated whole (the groups stay connected to each other);
# the groups are only drawn afterwards, on the recorded spikes: the first n
# and the next n neurons of a random permutation of the NE excitatory
# neurons (for n = NE/2, two random halves). Each group gives a filtered
# population activity L(t): spikes counted in BIN bins and convolved with
# the unit-area exponential kernel of time constant TAU_E
# (LFP.filtered_population_activity).
#
# f_peak is the dominant frequency of the whole-network rate of the SI
# regime: Welch PSD with segments of SEGMENT (PSD.psd), largest spectral
# peak in F_RANGE (PSD.peak_frequency). Coherence uses Welch segments of
# SEGMENT with 50% overlap. Phases are taken in the band
# f_peak +- HALF_BAND (4th-order Butterworth band-pass and Hilbert
# transform); EDGE is dropped at each end of the phase series (filter edge
# effects). Time-shifted control: L_2 circularly shifted by half the
# recording, which keeps the statistics (and the PSD) of each signal but
# breaks their alignment in time.
#
# (A) C_12(f_peak) for n in SIZES: mean +- SD over N_DRAWS random pairs of
#     groups. Dotted: time-shifted control.
# (B) Peak of the probability density of phi_1 - phi_2 (histogram of
#     PHASE_BINS, as in D), same pairs. Dashed: uniform density 1/(2 pi).
# (C) Magnitude-squared coherence C_12(f) for n in SIZES_CD. Dotted:
#     time-shifted control for the largest groups. Shaded: f_peak +-
#     HALF_BAND.
# (D) Probability density of phi_1 - phi_2 for n in SIZES_CD.
#
# Run from the repository root:
#   python figures/fig_coherence.py
# Writes figures/output/Fig_coherence.pdf and .png.

import os
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
from brian2 import ms, second

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'output')      # the figures (PDF and PNG)

from network.run_brunel import run_brunel, REGIMES
from measures.LFP import filtered_population_activity
from measures.coherence import coherence
from measures.PLV import instantaneous_phase, plv_pair, population_signal
from measures.PSD import peak_frequency, psd

FONTSIZE = 8
LABELSIZE = 10             # axis labels
TITLESIZE = 10             # panel title
plt.rcParams.update({'font.size': FONTSIZE, 'axes.labelsize': LABELSIZE,
                     'xtick.labelsize': FONTSIZE, 'ytick.labelsize': FONTSIZE})

T_START = 0.2              # s, initial transient left out of the analysis
T_END = 10.2               # s, end of the simulation
D = 2 * ms                 # synaptic delay
BIN = 1e-3                 # s, sampling step of L_1, L_2
TAU_E = 5e-3               # s, exponential kernel
SEGMENT = 0.256            # s, Welch segment (coherence and PSD)
F_MAX = 200                # Hz, upper limit of panel C
F_RANGE = (20, 400)        # Hz, where f_peak is looked for
HALF_BAND = 10.0           # Hz, phase band f_peak +- HALF_BAND
EDGE = 0.1                 # s, dropped at each end of the filtered phases
PHASE_BINS = np.linspace(-np.pi, np.pi, 73)  # rad, histograms of B and D
SPLIT_SEED = 0             # seed of the random permutation of C, D
SIZES_CD = {10: 0.4, 5000: 1.0}  # n of C, D: color intensity (1 = full)
SIZES = (10, 50, 500, 5000)  # neurons per group (A, B)
N_DRAWS = 20               # random pairs of groups per size (A, B)
DRAW_SEED = 1              # seed of the draws of A, B

# regime: (g, eta) of the anchor regimes (network/run_brunel.py), label and
# color (the colors of fig_sttc_pairs_E.py)
REGIME_STYLE = {'AI': dict(g=REGIMES['AI']['g'], eta=REGIMES['AI']['eta'],
                           label='AI', color='#000000'),
                'SI': dict(g=REGIMES['SI']['g'], eta=REGIMES['SI']['eta'],
                           label='SI', color='#D55E00')}


def style(ax):
    for spine in ('right', 'top'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE)


def shade(color, s):
    """color mixed with white, s = 1 full color, s = 0 white."""
    return tuple(1 - s * (1 - c) for c in to_rgb(color))


def simulate(name):
    """E spikes (i, t in s), NE and the whole-network rate y (Hz, sampled
    every dt s from t = 0)."""
    rs = REGIME_STYLE[name]
    result = run_brunel(rs['g'], rs['eta'], simtime=T_END * second, D=D)
    i = np.asarray(result['spE'].i)
    t = np.asarray(result['spE'].t / second)
    NE = result['NE']
    y, dt = population_signal(result)
    print(name, f'rate {len(t) / NE / T_END:.1f} Hz')
    return SimpleNamespace(i=i, t=t, NE=NE, y=y, dt=dt)


def dominant_frequency(sim):
    """f_peak of the whole-network rate, from T_START."""
    k0 = int(round(T_START / sim.dt))
    f, S = psd(sim.y[k0:], sim.dt, SEGMENT)
    return peak_frequency(f, S, *F_RANGE)


def disjoint_pair(perm, n):
    """Groups 1 and 2: the first n and the next n neurons of perm."""
    if 2 * n > len(perm):
        raise ValueError(f"two disjoint groups of {n} neurons need {2 * n} "
                         f"neurons, the population has {len(perm)}")
    return perm[:n], perm[n:2 * n]


def activity(sim, group):
    """Filtered activity L(t) (Hz, one sample per BIN from T_START) of the
    E neurons in group."""
    mask = np.zeros(sim.NE, dtype=bool)
    mask[group] = True
    spikes = SimpleNamespace(t=sim.t[mask[sim.i]] * second)
    k0 = int(round(T_START / BIN))
    return filtered_population_activity(spikes, len(group), TAU_E, BIN,
                                        T_END)[k0:]


def phases(L, band):
    edge = int(round(EDGE / BIN))
    return instantaneous_phase(L, 1 / BIN, band)[edge:-edge]


def phase_difference(phi1, phi2):
    return np.angle(np.exp(1j * (phi1 - phi2)))          # wrapped to (-pi, pi]


def peak_density(dphi):
    """Largest value of the probability density of dphi on PHASE_BINS."""
    return np.histogram(dphi, bins=PHASE_BINS, density=True)[0].max()


def analyse(sim, n, band):
    """Coherence (and its time-shifted control) and phase differences in
    band between two disjoint random groups of n E neurons."""
    perm = np.random.default_rng(SPLIT_SEED).permutation(sim.NE)
    L1, L2 = (activity(sim, g) for g in disjoint_pair(perm, n))
    f, C = coherence(L1, L2, BIN, SEGMENT)
    _, C_shift = coherence(L1, np.roll(L2, len(L2) // 2), BIN, SEGMENT)

    phi1, phi2 = phases(L1, band), phases(L2, band)
    return dict(f=f, C=C, C_shift=C_shift, dphi=phase_difference(phi1, phi2),
                plv=plv_pair(phi1, phi2))


def analyse_sizes(sim, f_peak, band):
    """C_12(f_peak), peak density of the phase differences and PLV in band
    between two disjoint random groups of n E neurons, and their
    time-shifted controls, for each n in SIZES and N_DRAWS draws. Arrays of
    shape (len(SIZES), N_DRAWS)."""
    rng = np.random.default_rng(DRAW_SEED)
    keys = ('C', 'peak', 'plv')
    out = {k + s: np.full((len(SIZES), N_DRAWS), np.nan)
           for k in keys for s in ('', '_shift')}
    for a, n in enumerate(SIZES):
        for b in range(N_DRAWS):
            perm = rng.permutation(sim.NE)
            L1, L2 = (activity(sim, g) for g in disjoint_pair(perm, n))
            phi1 = phases(L1, band)
            for s, L in (('', L2), ('_shift', np.roll(L2, len(L2) // 2))):
                f, C = coherence(L1, L, BIN, SEGMENT)
                phi2 = phases(L, band)
                out['C' + s][a, b] = C[np.argmin(np.abs(f - f_peak))]
                out['peak' + s][a, b] = peak_density(
                    phase_difference(phi1, phi2))
                out['plv' + s][a, b] = plv_pair(phi1, phi2)
    return out


def plot(data, f_peak, band):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))
    (axA, axB), (axC, axD) = axes
    n_max = max(SIZES_CD)
    band_label = f'{band[0]:.0f}-{band[1]:.0f} Hz'

    # A, B: summaries against the group size
    for ax, key, ylabel, title in (
            (axA, 'C', '$C_{12}(f_{peak})$',
             f'Coherence at {f_peak:.0f} Hz'),
            (axB, 'peak', 'Peak probability density',
             f'Phase differences, {band_label}')):
        for name, rs in REGIME_STYLE.items():
            s = data[name]['sizes']
            ax.errorbar(SIZES, np.nanmean(s[key], axis=1),
                        yerr=np.nanstd(s[key], axis=1), color=rs['color'],
                        lw=1, marker='o', ms=3, capsize=2, label=rs['label'])
            ax.plot(SIZES, np.nanmean(s[key + '_shift'], axis=1),
                    color=rs['color'], lw=0.6, ls=':', marker='o', ms=2,
                    mfc='none')
        ax.set_xscale('log')
        ax.set_xticks(SIZES)
        ax.set_xticklabels([str(n) for n in SIZES])
        ax.minorticks_off()
        ax.set_title(title, fontsize=TITLESIZE, fontweight='bold')
        ax.set_xlabel('Neurons per group, $n$')
        ax.set_ylabel(ylabel)
    axA.plot([], [], color='0.4', lw=0.6, ls=':', label='time-shifted control')
    axA.set_ylim(0, 1.02)
    axA.legend(frameon=False, fontsize=FONTSIZE, loc='best')
    axB.axhline(1 / (2 * np.pi), color='0.6', lw=0.6, ls='--',
                label='uniform')
    axB.set_ylim(bottom=0)
    axB.legend(frameon=False, fontsize=FONTSIZE, loc='best')

    # C, D: spectra and distributions for two group sizes
    axC.axvspan(*band, color='0.9', lw=0, zorder=0)
    for name, rs in REGIME_STYLE.items():
        for n, s in SIZES_CD.items():
            d = data[name]['groups'][n]
            color = shade(rs['color'], s)
            sel = (d['f'] > 0) & (d['f'] <= F_MAX)
            axC.plot(d['f'][sel], d['C'][sel], color=color, lw=1,
                     label=f"{rs['label']}, n = {n}")
            axD.hist(d['dphi'], bins=PHASE_BINS, density=True,
                     histtype='step', color=color, lw=1)
        d = data[name]['groups'][n_max]
        sel = (d['f'] > 0) & (d['f'] <= F_MAX)
        axC.plot(d['f'][sel], d['C_shift'][sel], color=rs['color'], lw=0.6,
                 ls=':')
    axC.plot([], [], color='0.4', lw=0.6, ls=':',
             label=f'time-shifted control, n = {n_max}')
    axC.set_xlim(0, F_MAX)
    axC.set_ylim(0, 1.02)
    axC.set_title('Coherence between disjoint E groups', fontsize=TITLESIZE,
                  fontweight='bold')
    axC.set_xlabel('Frequency (Hz)')
    axC.set_ylabel('$C_{12}(f)$')
    axC.legend(frameon=False, fontsize=FONTSIZE, loc='best')

    axD.axhline(1 / (2 * np.pi), color='0.6', lw=0.6, ls='--',
                label='uniform')
    axD.set_xlim(-np.pi, np.pi)
    axD.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    axD.set_xticklabels(['$-\\pi$', '$-\\pi/2$', '0', '$\\pi/2$', '$\\pi$'])
    axD.set_title(f'Phase differences, {band_label}', fontsize=TITLESIZE,
                  fontweight='bold')
    axD.set_xlabel('$\\phi_1(t) - \\phi_2(t)$ (rad)')
    axD.set_ylabel('Probability density')
    axD.legend(frameon=False, fontsize=FONTSIZE, loc='upper right')

    for ax, letter in zip(axes.flat, 'ABCD'):
        style(ax)
        ax.text(-0.15, 1.08, letter, transform=ax.transAxes,
                fontsize=TITLESIZE, fontweight='bold')
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    sims = {name: simulate(name) for name in REGIME_STYLE}
    f_peak = dominant_frequency(sims['SI'])
    band = (f_peak - HALF_BAND, f_peak + HALF_BAND)
    print(f'SI f_peak {f_peak:.1f} Hz, band {band[0]:.1f}-{band[1]:.1f} Hz')

    data = {name: dict(groups={n: analyse(sim, n, band) for n in SIZES_CD},
                       sizes=analyse_sizes(sim, f_peak, band))
            for name, sim in sims.items()}
    for name, dd in data.items():
        for n, d in dd['groups'].items():
            sel = (d['f'] >= band[0]) & (d['f'] <= band[1])
            print(f"{name}, n = {n:4d}: PLV {d['plv']:.3f}, "
                  f"peak density {peak_density(d['dphi']):.2f}, "
                  f"C in band {d['C'][sel].mean():.2f} "
                  f"(control {d['C_shift'][sel].mean():.2f})")
        s = dd['sizes']
        for a, n in enumerate(SIZES):
            line = f"  {N_DRAWS} draws, n = {n:4d}:"
            for k in ('C', 'peak', 'plv'):
                line += (f" {k} {np.nanmean(s[k][a]):.3f}"
                         f" +- {np.nanstd(s[k][a]):.3f}"
                         f" (control {np.nanmean(s[k + '_shift'][a]):.3f}),")
            print(line.rstrip(','))
    fig = plot(data, f_peak, band)
    for ext in ('pdf', 'png'):
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, f'Fig_coherence.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print('saved', path)
