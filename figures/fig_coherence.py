# Figure 9: coherence and phase relationships between two disjoint halves of
# the excitatory population, for candidate AI and SI regimes of the Brunel
# network.
#
# The network is simulated whole (the two halves stay connected to each
# other); the split is only made afterwards, on the recorded spikes. The NE
# excitatory neurons are randomly divided into two groups of NE/2, and each
# group gives a filtered population activity L_1(t), L_2(t): spikes counted
# in BIN bins and convolved with the unit-area exponential kernel of time
# constant TAU_E (LFP.filtered_population_activity).
#
# (A) Magnitude-squared coherence C_12(f), Welch segments of SEGMENT with
#     50% overlap. Dotted lines: control with L_2 circularly shifted by half
#     the recording, which keeps the statistics (and the PSD) of each signal
#     but breaks their alignment in time.
# (B) Distribution of the phase difference phi_1 - phi_2 after band-pass
#     filtering in BAND (4th-order Butterworth) and Hilbert transform; EDGE
#     is dropped at each end of the phase series (filter edge effects).
#
# Run from the repository root:
#   python figures/fig_coherence.py
# Writes figures/output/Fig_coherence.pdf and .png.

import os
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import ms, second

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'output')      # the figures (PDF and PNG)
sys.path.insert(0, os.path.dirname(HERE))

from network.run_brunel_v2 import run_brunel
from measures.LFP import filtered_population_activity
from measures.coherence import coherence
from measures.PLV import instantaneous_phase, plv_pair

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
SEGMENT = 0.256            # s, Welch segment
F_MAX = 200                # Hz, upper limit of panel A
BAND = (135, 160)          # Hz, band of the phase analysis
EDGE = 0.1                 # s, dropped at each end of the filtered phases
SPLIT_SEED = 0             # seed of the random split

# regime: (g, eta), label and color (the colors of fig_sttc_pairs_E.py)
REGIME_STYLE = {'AI': dict(g=5.0, eta=2.00, label='AI candidate',
                           color='#000000'),
                'SI': dict(g=6.0, eta=4.0, label='SI candidate',
                           color='#D55E00')}


def style(ax):
    for spine in ('right', 'top'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE)


def simulate(name):
    """Filtered activities L_1, L_2 (Hz, one sample per BIN from T_START)
    of two random disjoint halves of the excitatory population."""
    rs = REGIME_STYLE[name]
    result = run_brunel(rs['g'], rs['eta'], simtime=T_END * second, D=D)
    i = np.asarray(result['spE'].i)
    t = np.asarray(result['spE'].t / second)

    NE = result['NE']
    groups = np.split(np.random.default_rng(SPLIT_SEED).permutation(NE), 2)
    k0 = int(round(T_START / BIN))
    L = []
    for group in groups:
        keep = np.isin(i, group)
        spikes = SimpleNamespace(t=t[keep] * second)
        L.append(filtered_population_activity(spikes, len(group), TAU_E,
                                              BIN, T_END)[k0:])
    print(name, f'rate {len(t) / NE / T_END:.1f} Hz')
    return L


def analyse(L1, L2):
    """Coherence (and its time-shifted control) and phase differences."""
    f, C = coherence(L1, L2, BIN, SEGMENT)
    _, C_shift = coherence(L1, np.roll(L2, len(L2) // 2), BIN, SEGMENT)

    fs = 1 / BIN
    edge = int(round(EDGE / BIN))
    phi1 = instantaneous_phase(L1, fs, BAND)[edge:-edge]
    phi2 = instantaneous_phase(L2, fs, BAND)[edge:-edge]
    dphi = np.angle(np.exp(1j * (phi1 - phi2)))          # wrapped to (-pi, pi]
    return dict(f=f, C=C, C_shift=C_shift, dphi=dphi,
                plv=plv_pair(phi1, phi2))


def plot(data):
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.0, 2.8))

    axA.axvspan(*BAND, color='0.9', lw=0, zorder=0)
    for name, rs in REGIME_STYLE.items():
        d = data[name]
        sel = (d['f'] > 0) & (d['f'] <= F_MAX)
        axA.plot(d['f'][sel], d['C'][sel], color=rs['color'], lw=1,
                 label=rs['label'])
        axA.plot(d['f'][sel], d['C_shift'][sel], color=rs['color'], lw=0.6,
                 ls=':')
    axA.plot([], [], color='0.4', lw=0.6, ls=':', label='time-shifted control')
    axA.set_xlim(0, F_MAX)
    axA.set_ylim(0, 1.02)
    axA.set_title('Coherence between disjoint E halves', fontsize=TITLESIZE,
                  fontweight='bold')
    axA.set_xlabel('Frequency (Hz)')
    axA.set_ylabel('$C_{12}(f)$')
    axA.legend(frameon=False, fontsize=FONTSIZE, loc='lower left')
    style(axA)

    bins = np.linspace(-np.pi, np.pi, 73)
    for name, rs in REGIME_STYLE.items():
        d = data[name]
        axB.hist(d['dphi'], bins=bins, density=True, histtype='step',
                 color=rs['color'], lw=1,
                 label=f"{rs['label'].split()[0]}: PLV = {d['plv']:.2f}")
    axB.axhline(1 / (2 * np.pi), color='0.6', lw=0.6, ls='--',
                label='uniform')
    axB.set_xlim(-np.pi, np.pi)
    axB.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    axB.set_xticklabels(['$-\\pi$', '$-\\pi/2$', '0', '$\\pi/2$', '$\\pi$'])
    axB.set_title(f'Phase differences, {BAND[0]}-{BAND[1]} Hz',
                  fontsize=TITLESIZE, fontweight='bold')
    axB.set_xlabel('$\\phi_1(t) - \\phi_2(t)$ (rad)')
    axB.set_ylabel('Probability density')
    axB.legend(frameon=False, fontsize=FONTSIZE, loc='upper right')
    style(axB)

    for ax, letter in ((axA, 'A'), (axB, 'B')):
        ax.text(-0.15, 1.08, letter, transform=ax.transAxes,
                fontsize=TITLESIZE, fontweight='bold')
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    data = {name: analyse(*simulate(name)) for name in REGIME_STYLE}
    for name, d in data.items():
        band = (d['f'] >= BAND[0]) & (d['f'] <= BAND[1])
        print(name, f"PLV {d['plv']:.3f}, "
              f"C in band {d['C'][band].mean():.2f} "
              f"(control {d['C_shift'][band].mean():.2f})")
    fig = plot(data)
    for ext in ('pdf', 'png'):
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, f'Fig_coherence.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print('saved', path)
