# Figure: synchrony index chi of the excitatory population against the
# number N of recorded neurons, computed from the membrane potentials and
# from the filtered spike trains, in the AI and SI anchor regimes of the
# Brunel network (REGIMES of network/run_brunel.py, D = 2 ms).
#
# The network is simulated once per regime with the defaults of run_brunel
# (2 s, seed 12345: the same spikes as the anchor-regime runs of the other
# figures, since recording v does not change the simulation), and the
# membrane potential of every cell is recorded at every time step
# (v_fraction = 1). For every N in N_CELLS below the number of E cells, and
# for all 10000 E cells, chi is computed over [T_START, 2 s) from the first
# N cells. The cells are wired at random, so the first N cells are a random
# sample of N cells.
#
# Two signals are used for each cell:
#   membrane potential  u_i = V_i(t)
#                       (measures.synchrony_index.synchrony_index_signals)
#   spike train         u_i = spikes of cell i filtered by a Gaussian kernel
#                       of width H_KERNEL
#                       (measures.synchrony_index.synchrony_index_monitor)
# The membrane potential can hold correlated subthreshold fluctuations even
# when the spikes are only weakly coordinated. For the spike trains only the
# cells that fire in [T_START, 2 s) are used, and N counts the first N of
# them: a silent cell has no spike train, and would only add a cell of zero
# variance.
#
# (A, B) chi against N, as in Potjans & Diesmann (2014), Fig. S8.
# (C, D) chi^2 against 1/N, on a logarithmic chi^2 axis so that the small
#        spike-train values of D can be told apart. chi^2_inf (star at
#        1/N = 0, value in the panel) is computed from all n cells, by
#        solving chi^2(n) = chi^2_inf + (1 - chi^2_inf) / n for chi^2_inf:
#            chi^2_inf = (n chi^2(n) - 1) / (n - 1).
#
# The network has a fixed size (12500 neurons): chi^2_inf is a property of
# this network, and it includes the fluctuations of the network activity
# due to its finite size. The I cells have the same parameters and the same
# in-degrees as the E cells in this model, and give the same chi.
#
# Run from the repository root:
#   python figures/fig_chi_voltage.py
# Writes figures/output/Fig_chi_voltage.pdf and .png.

import os
from types import SimpleNamespace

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
from measures.synchrony_index import synchrony_index_monitor, \
    synchrony_index_signals

FONTSIZE = 8
LABELSIZE = 10             # axis labels
TITLESIZE = 10             # panel title
plt.rcParams.update({'font.size': FONTSIZE, 'axes.labelsize': LABELSIZE,
                     'xtick.labelsize': FONTSIZE, 'ytick.labelsize': FONTSIZE})

T_START = 0.2              # s, initial transient left out of the analysis
V_FRACTION = 1.0           # fraction of the cells of each population recorded
H_KERNEL = 0.5e-3            # s, width of the Gaussian kernel on the spikes
N_CELLS = np.array([1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000,
                    10000])

# regime: label, color (the colors of fig_sttc_pairs_E.py) and marker
REGIME_STYLE = {'AI': dict(label='AI', color='#000000', marker='o'),
                'SI': dict(label='SI', color='#D55E00', marker='s')}
SIGNALS = {'V': 'Membrane potential',
           'S': f'Spike trains (h = {H_KERNEL * 1e3:g} ms)'}


def style(ax):
    for spine in ('right', 'top'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE)


def simulate(name):
    """Excitatory cells of one regime: membrane potentials (one row per
    cell, one column per time step in [T_START, end)), spikes (an object
    with .i, .t and .clock.dt like a SpikeMonitor), the end of the
    simulation (s) and the mean firing rate (Hz)."""
    result = run_brunel(**REGIMES[name], record_v=True, v_fraction=V_FRACTION)
    monitor = result['vE']
    dt = float(monitor.clock.dt / second)
    k0 = int(round(T_START / dt))
    v = np.ascontiguousarray(monitor.v_[:, k0:])
    t_end = float(monitor.t[-1] / second) + dt
    sp = result['spE']
    spikes = SimpleNamespace(i=np.array(sp.i), t=np.array(sp.t / second) * second,
                             clock=SimpleNamespace(dt=sp.clock.dt))
    rate = len(sp.i) / result['NE'] / t_end
    return v, spikes, t_end, rate


def chi2_curve(chi_of_first, n):
    """chi^2 of the first N cells, for each N in N_CELLS below n and for
    all n cells, with chi_of_first(N) the chi of the first N cells.

    Returns a dict with the values of N, chi^2 at each N, and chi2_inf from
    all n cells: chi^2(n) = chi2_inf + (1 - chi2_inf) / n solved for
    chi2_inf.
    """
    sizes = np.append(N_CELLS[N_CELLS < n], n)
    chi2 = np.array([chi_of_first(N) ** 2 for N in sizes])
    chi2_inf = (n * chi2[-1] - 1) / (n - 1)
    return dict(N=sizes, chi2=chi2, chi2_inf=chi2_inf)


def firing_cells(spikes, t_end):
    """Spikes of the cells that fire in [T_START, t_end), relabelled
    0 .. n_firing - 1 in their original order, and n_firing. A spike is in
    the window if its time step is, as in synchrony_index_monitor."""
    dt = float(spikes.clock.dt / second)
    t = np.asarray(spikes.t / second)
    k = np.round((t - T_START) / dt).astype(int)
    inside = (k >= 0) & (k < int(np.round((t_end - T_START) / dt)))
    i = spikes.i[inside]
    firing = np.unique(i)                 # original labels, in order
    label = np.full(i.max() + 1, -1)
    label[firing] = np.arange(len(firing))
    return SimpleNamespace(i=label[i], t=t[inside] * second,
                           clock=spikes.clock), len(firing)


def analyse(v, spikes, t_end):
    """chi^2 curves of the membrane potentials of all cells ('V') and of the
    filtered spike trains of the cells that fire ('S')."""
    n = v.shape[0]
    firing, n_firing = firing_cells(spikes, t_end)
    return {'V': chi2_curve(lambda N: synchrony_index_signals(v[:N]), n),
            'S': chi2_curve(lambda N: synchrony_index_monitor(
                firing, N, H_KERNEL, T_START, t_end), n_firing)}


N_INF = 1e12               # N of the tick labelled infinity, at 1/N ~ 0


def reciprocal(x):
    """1/x, maps 1/N to N for the top axis of C, D (x = 0 gives 1e12)."""
    return 1 / np.maximum(np.asarray(x, dtype=float), 1 / N_INF)


def plot(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6), sharey='row')
    # lower limit of the log axis of C, D: half the smallest chi^2
    y_min = 0.5 * min(min(d['chi2'].min(), d['chi2_inf'])
                      for regime in data.values() for d in regime.values())
    for col, (signal, title) in enumerate(SIGNALS.items()):
        axN, axX = axes[0, col], axes[1, col]
        values = []                        # chi^2_inf of each regime, as text
        for name, rs in REGIME_STYLE.items():
            d = data[name][signal]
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

        n = max(data[name][signal]['N'][-1] for name in REGIME_STYLE)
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
        axX.set_yscale('log')
        axX.set_ylim(y_min, 1.3)
        axX.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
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

    axes[0, 0].set_ylabel('Synchrony $\\chi$ (E cells)')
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
        v, spikes, t_end, rate = simulate(name)
        data[name] = analyse(v, spikes, t_end)
        del v, spikes
        print(f"{name}: E rate {rate:.1f} Hz")
        for signal, d in data[name].items():
            print(f"  {SIGNALS[signal]}: {d['N'][-1]} cells")
            for N, c in zip(d['N'], d['chi2']):
                print(f"    N = {N:5d}  chi^2 = {c:.4f}")
            print(f"    chi^2_inf = {d['chi2_inf']:.4f} "
                  f"(chi_inf = {np.sqrt(d['chi2_inf']):.3f})")
    fig = plot(data)
    for ext in ('pdf', 'png'):
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, f'Fig_chi_voltage.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print('saved', path)
