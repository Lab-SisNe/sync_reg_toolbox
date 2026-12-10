# Figure: synchrony index chi of the excitatory population against the number N
# of recorded neurons, computed from the membrane potentials and from the
# filtered spike trains, in the AI and SI reference simulations of the Brunel
# network (REGIMES of sync_reg_toolbox/network/run_brunel.py, D = 2 ms).
#
# Each regime is simulated with the shared settings, recording the
# membrane potential of every cell (recording does not change the spikes).
# For every N in N_CELLS below the number of E cells, and for all of them,
# chi is computed over [T_START, end) from the first N cells; the cells are
# wired at random, so the first N are a random sample. Two signals per cell:
#   membrane potential  u_i = V_i(t)
#                       (sync_reg_toolbox.measures.synchrony_index
#                       .synchrony_index_signals)
#   spike train         u_i = spikes of cell i filtered by a Gaussian kernel
#                       of width H_KERNEL (synchrony_index.synchrony_index)
# For the spike trains only the cells that fire after T_START count: a
# silent cell would only add a signal of zero variance.
#
# (A, B) chi against N, as in Potjans & Diesmann (2014), Fig. S8.
# (C, D) chi^2 against 1/N, on a logarithmic axis. chi^2_inf (star at
#        1/N = 0) is computed from all n cells, by solving
#        chi^2(n) = chi^2_inf + (1 - chi^2_inf) / n:
#            chi^2_inf = (n chi^2(n) - 1) / (n - 1).
#        Dashed: the theory chi^2_inf + (1 - chi^2_inf) / N for every N.
# The network has a fixed size, so chi^2_inf includes the fluctuations of
# its activity due to that size.
#
# Run from the repository root:
#   python figures/fig_synchrony_index.py
# Writes figures/output/Fig_synchrony_index.svg and .pdf.

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

from sync_reg_toolbox.helpers.trains import active_trains
from sync_reg_toolbox.measures.synchrony_index import (
    synchrony_index, synchrony_index_signals)
from settings import COLORS, T_START, panel_labels, save, simulate, style

REGIMES_SHOWN = {'AI': 'o', 'SI': 's'}     # regime: marker
H_KERNEL = 0.5e-3          # s, width of the Gaussian kernel on the spikes
N_CELLS = np.array([1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000,
                    10000])
SIGNALS = {'V': 'Membrane potential',
           'S': f'Spike trains ($h$ = {H_KERNEL * 1e3:g} ms)'}
N_INF = 1e12               # N of the tick labelled infinity, at 1/N ~ 0


def chi2_curve(chi_of_first, n):
    """chi^2 of the first N cells for each N in N_CELLS below n and for all
    n, with chi_of_first(N) the chi of the first N cells, and chi2_inf."""
    sizes = np.append(N_CELLS[N_CELLS < n], n)
    chi2 = np.array([chi_of_first(N) ** 2 for N in sizes])
    return dict(N=sizes, chi2=chi2, chi2_inf=(n * chi2[-1] - 1) / (n - 1))


def analyse(name):
    """chi^2 curves of the membrane potentials of all E cells ('V') and of
    the filtered spike trains of the E cells that fire ('S')."""
    data = simulate(name, record_v=True, v_fraction=1.0, v_populations=('E',))
    dt, t_end = data['dt'], data['t_end']
    v = data['v_E'][:, int(np.searchsorted(data['t_v'], T_START)):]   # from T_START
    firing = active_trains(data['trains_E'], T_START, t_end, dt)
    rate = sum(len(ts) for ts in data['trains_E']) / len(data['trains_E']) \
        / t_end
    print(f'{name}: E rate {rate:.1f} Hz, {v.shape[0]} cells, '
          f'{len(firing)} firing')
    return {'V': chi2_curve(lambda N: synchrony_index_signals(v[:N]),
                            v.shape[0]),
            'S': chi2_curve(lambda N: synchrony_index(firing[:N], H_KERNEL,
                                                      dt, T_START, t_end),
                            len(firing))}


def reciprocal(x):
    """1/x, maps 1/N to N for the top axis of C, D (x = 0 gives N_INF)."""
    return 1 / np.maximum(np.asarray(x, dtype=float), 1 / N_INF)


def plot(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6), sharey='row')
    y_min = 0.5 * min(min(d['chi2'].min(), d['chi2_inf'])
                      for regime in data.values() for d in regime.values())
    x_theory = np.linspace(0, 1, 200)      # 1/N
    for col, (signal, title) in enumerate(SIGNALS.items()):
        axN, axX = axes[0, col], axes[1, col]
        values = []                        # chi^2_inf of each regime, as text
        for name, marker in REGIMES_SHOWN.items():
            d, color = data[name][signal], COLORS[name]
            axN.plot(d['N'], np.sqrt(d['chi2']), color=color, marker=marker,
                     markersize=3.5, lw=1, clip_on=False)
            axX.plot(1 / d['N'], d['chi2'], color=color, marker=marker,
                     markersize=3.5, lw=1, clip_on=False)
            axX.plot(0, d['chi2_inf'], color=color, marker='*', markersize=9,
                     clip_on=False, zorder=5)
            c = d['chi2_inf']               # theory: c + (1 - c) / N
            axX.plot(x_theory, c + (1 - c) * x_theory, color=color, lw=0.8,
                     ls='--', zorder=0)
            values.append(rf"{name}: $\chi^2_\infty$ = {d['chi2_inf']:.3f}, "
                          rf"$\chi_\infty$ = {np.sqrt(d['chi2_inf']):.2f}")
        axX.text(0.97, 0.04, '\n'.join(values), transform=axX.transAxes,
                 ha='right', va='bottom', linespacing=1.6)

        n = max(data[name][signal]['N'][-1] for name in REGIMES_SHOWN)
        axN.set_xscale('log')
        axN.set_xlim(0.8, n)
        axN.set_xticks([t for t in (1, 10, 100, 1000) if t < n] + [n])
        axN.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        axN.xaxis.set_minor_locator(NullLocator())
        axN.set_ylim(0, 1.05)
        axN.set_title(title)
        axN.set_xlabel('Number of recorded neurons $N$')

        axX.set_xlim(0, 1.02)
        axX.set_yscale('log')
        axX.set_ylim(y_min, 1.3)
        axX.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        axX.set_xlabel('$1/N$')
        top = axX.secondary_xaxis('top', functions=(reciprocal, reciprocal))
        top.set_xticks([1, 2, 3, 5, 10, N_INF])
        top.xaxis.set_minor_locator(NullLocator())
        top.xaxis.set_major_formatter(FuncFormatter(
            lambda v, _: '$\\infty$' if v >= N_INF else f'{v:g}'))
        top.tick_params(length=2, pad=1)
        top.spines['top'].set_color('0.6')
        top.set_xlabel('$N$', labelpad=2)
        style(axN)
        style(axX)

    axes[0, 0].set_ylabel('Synchrony $\\chi$ (E cells)')
    axes[1, 0].set_ylabel('$\\chi^2$')
    handles = [Line2D([], [], color=COLORS[name], marker=marker,
                      markersize=3.5, lw=1, label=name)
               for name, marker in REGIMES_SHOWN.items()]
    handles.append(Line2D([], [], color='0.4', marker='*', markersize=9,
                          ls='none', label='$\\chi^2_\\infty$'))
    handles.append(Line2D([], [], color='0.4', lw=0.8, ls='--',
                          label='Theoretical curve'))
    fig.legend(handles=handles, frameon=False, ncol=4, loc='lower center',
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(h_pad=2.0, rect=(0, 0.04, 1, 1))
    panel_labels(fig, axes.ravel(), 'ABCD')
    return fig


if __name__ == '__main__':
    data = {}
    for name in REGIMES_SHOWN:
        data[name] = analyse(name)
        for signal, d in data[name].items():
            print(f"  {SIGNALS[signal]}: chi^2_inf = {d['chi2_inf']:.4f}")
    save(plot(data), 'Fig_synchrony_index')
