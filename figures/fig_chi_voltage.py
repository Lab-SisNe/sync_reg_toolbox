# Figure: synchrony index chi of the membrane potentials against the number
# N of recorded neurons, for the excitatory and inhibitory populations in the
# AI and SI anchor regimes of the Brunel network (REGIMES of
# network/run_brunel.py, D = 2 ms).
#
# The network is simulated once per regime with the defaults of run_brunel
# (2 s, seed 12345: the same spikes as the anchor-regime runs of the other
# figures, since recording v does not change the simulation), and the
# membrane potential of every cell is recorded at every time step
# (v_fraction = 1: 10000 E and 2500 I cells). For every N in N_CELLS below
# the population size, and for the whole population, chi is computed over
# [T_START, 2 s) from the first N cells of the population
# (measures.synchrony_index.synchrony_index_signals). The cells are wired at
# random, so the first N cells are a random sample of N cells.

# (A, B) chi against N, as in Potjans & Diesmann (2014), Fig. S8.
# (C, D) chi^2 against 1/N. chi^2_inf (star at 1/N = 0, value in the panel) is computed
#        from the whole population of n cells, by solving
#        chi^2(n) = chi^2_inf + (1 - chi^2_inf) / n for chi^2_inf:
#            chi^2_inf = (n chi^2(n) - 1) / (n - 1).
#
# The network has a fixed size (12500 neurons): chi^2_inf is a property of
# this network, and it includes the fluctuations of the network activity
# due to its finite size. E and I cells have the same parameters and the
# same in-degrees in this model, so the two populations differ only in
# their number of cells.
#
# Run from the repository root:
#   python figures/fig_chi_voltage.py
# Writes figures/output/Fig_chi_voltage.pdf and .png.

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import second
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'output')      # the figures (PDF and PNG)

from network.run_brunel import run_brunel, REGIMES
from measures.synchrony_index import synchrony_index_signals

FONTSIZE = 8
LABELSIZE = 10             # axis labels
TITLESIZE = 10             # panel title
plt.rcParams.update({'font.size': FONTSIZE, 'axes.labelsize': LABELSIZE,
                     'xtick.labelsize': FONTSIZE, 'ytick.labelsize': FONTSIZE})

T_START = 0.2              # s, initial transient left out of the analysis
V_FRACTION = 1.0           # fraction of the cells of each population recorded
N_CELLS = np.array([1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000,
                    10000])

# regime: label, color (the colors of fig_sttc_pairs_E.py) and marker
REGIME_STYLE = {'AI': dict(label='AI', color='#000000', marker='o'),
                'SI': dict(label='SI', color='#D55E00', marker='s')}
POPULATIONS = {'E': 'Excitatory', 'I': 'Inhibitory'}


def style(ax):
    for spine in ('right', 'top'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE)


def simulate(name):
    """Membrane potentials (V, one row per recorded cell, one column per
    time step in [T_START, end)) of each population, {'E': .., 'I': ..},
    and the mean firing rate (Hz) of each population."""
    result = run_brunel(**REGIMES[name], record_v=True, v_fraction=V_FRACTION)
    v, rates = {}, {}
    for pop in POPULATIONS:
        monitor = result['v' + pop]
        k0 = int(round(T_START / float(monitor.clock.dt / second)))
        v[pop] = np.ascontiguousarray(monitor.v_[:, k0:])
        t_end = float(monitor.t[-1] / second) + float(monitor.clock.dt / second)
        rates[pop] = len(result['sp' + pop].t) / result['N' + pop] / t_end
    return v, rates


def analyse(v):
    """chi^2 of the first N cells, for each N in N_CELLS and for all n cells.

    Returns a dict with the values of N, chi^2 at each N, and chi2_inf from
    all n cells: chi^2(n) = chi2_inf + (1 - chi2_inf) / n solved for
    chi2_inf.
    """
    n = v.shape[0]
    sizes = np.append(N_CELLS[N_CELLS < n], n)
    chi2 = np.array([synchrony_index_signals(v[:N]) ** 2 for N in sizes])
    chi2_inf = (n * chi2[-1] - 1) / (n - 1)
    return dict(N=sizes, chi2=chi2, chi2_inf=chi2_inf)


N_INF = 1e12               # N of the tick labelled infinity, at 1/N ~ 0


def reciprocal(x):
    """1/x, maps 1/N to N for the top axis of C, D (x = 0 gives 1e12)."""
    return 1 / np.maximum(np.asarray(x, dtype=float), 1 / N_INF)


def plot(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6), sharey='row')
    for col, (pop, title) in enumerate(POPULATIONS.items()):
        axN, axX = axes[0, col], axes[1, col]
        values = []                        # chi^2_inf of each regime, as text
        for name, rs in REGIME_STYLE.items():
            d = data[name][pop]
            axN.plot(d['N'], np.sqrt(d['chi2']), color=rs['color'],
                     marker=rs['marker'], markersize=3.5, lw=1, clip_on=False)

            axX.plot(1 / d['N'], d['chi2'], color=rs['color'],
                     marker=rs['marker'], markersize=3.5, lw=1, clip_on=False)
            axX.plot(0, d['chi2_inf'], color=rs['color'], marker='*',
                     markersize=9, clip_on=False, zorder=5)
            values.append(rf"{rs['label']}: $\chi^2_\infty$ = "
                          rf"{d['chi2_inf']:.3f}, $\chi_\infty$ = "
                          rf"{np.sqrt(d['chi2_inf']):.2f}")
        axX.text(0.97, 0.04, '\n'.join(values), transform=axX.transAxes,
                 ha='right', va='bottom', fontsize=FONTSIZE, linespacing=1.6)

        n = data['AI'][pop]['N'][-1]           # number of cells of pop
        axN.set_xscale('log')
        axN.set_xlim(0.8, n)
        axN.set_xticks([t for t in (1, 10, 100, 1000) if t < n] + [n])
        axN.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        axN.xaxis.set_minor_locator(NullLocator())
        axN.set_ylim(0, 1.05)
        axN.set_title(title, fontsize=TITLESIZE, fontweight='bold')
        axN.set_xlabel('Number of recorded neurons $N$')
        style(axN)

        axX.set_xlim(0, 1.02)
        axX.set_ylim(0, 1.05)
        axX.set_xlabel('$1/N$')
        style(axX)
        top = axX.secondary_xaxis('top', functions=(reciprocal, reciprocal))
        top.set_xticks([1, 2, 3, 5, 10, N_INF])
        top.xaxis.set_minor_locator(NullLocator())
        top.xaxis.set_major_formatter(FuncFormatter(
            lambda v, _: '$\\infty$' if v >= N_INF else f'{v:g}'))
        top.tick_params(labelsize=FONTSIZE - 1, length=2, pad=1)
        top.spines['top'].set_color('0.6')
        top.set_xlabel('$N$', fontsize=FONTSIZE, labelpad=2)

    axes[0, 0].set_ylabel('Membrane potential\nsynchrony $\\chi$')
    axes[1, 0].set_ylabel('$\\chi^2$')

    handles = [Line2D([], [], color=rs['color'], marker=rs['marker'],
                      markersize=3.5, lw=1, label=rs['label'])
               for rs in REGIME_STYLE.values()]
    handles += [Line2D([], [], color='0.4', marker='*', markersize=9,
                       ls='none', label='$\\chi^2_\\infty$ (C, D)')]
    fig.legend(handles=handles, frameon=False, fontsize=FONTSIZE, ncol=3,
               loc='lower center', bbox_to_anchor=(0.5, 0.0))

    for ax, letter in zip(axes.flat, 'ABCD'):
        ax.text(-0.15, 1.08, letter, transform=ax.transAxes,
                fontsize=TITLESIZE, fontweight='bold')
    fig.tight_layout(h_pad=2.0, rect=(0, 0.04, 1, 1))
    return fig


if __name__ == '__main__':
    data = {}
    for name in REGIME_STYLE:
        v, rates = simulate(name)
        data[name] = {pop: analyse(v[pop]) for pop in POPULATIONS}
        del v
        for pop, d in data[name].items():
            print(f"{name} {pop}: rate {rates[pop]:.1f} Hz, "
                  f"{d['N'][-1]} cells recorded")
            for N, c in zip(d['N'], d['chi2']):
                print(f"  N = {N:5d}  chi^2 = {c:.4f}")
            print(f"  chi^2_inf = {d['chi2_inf']:.4f} "
                  f"(chi_inf = {np.sqrt(d['chi2_inf']):.3f})")
    fig = plot(data)
    for ext in ('pdf', 'png'):
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, f'Fig_chi_voltage.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print('saved', path)
