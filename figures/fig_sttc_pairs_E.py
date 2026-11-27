# Figure: dependence of the mean pairwise STTC (window STTC_DELTA) on the
# number of pairs it is averaged over, in the AI and SI anchor regimes of
# the Brunel network (REGIMES of network/run_brunel.py, D = 2 ms), for the
# excitatory neurons.
#
# For each seed, N_PAIRS[-1] random pairs of distinct neurons that fire
# after T_START are drawn (measures.STTC.sttc_pairs), and the mean STTC of
# the first n of them is taken for every n in N_PAIRS (the pair sets are
# nested). Values are relative to the mean STTC of N_PAIRS[-1] pairs drawn
# with SEED; the repetitions use seeds SEED + 1 .. SEED + N_SEEDS. Markers
# are the mean over the repetitions, whiskers +-1 s.d.
# fig_sttc_pairs_I.py makes the same figure for the inhibitory neurons.
#
# Run from the repository root:
#   python figures/fig_sttc_pairs_E.py
# Writes figures/output/Fig_sttc_pairs_E.svg and .pdf.

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullLocator

from measures.STTC import sttc_pairs
from settings import (COLORS, SEED, STTC_DELTA, T_START, save, simulate,
                      style)

REGIMES_SHOWN = ('AI', 'SI')
N_PAIRS = np.array([10, 50, 100, 500, 1000, 5000])
N_SEEDS = 10               # repetitions


def run(population):
    """Mean STTC of the first n pairs for every n in N_PAIRS, relative to
    the reference, {regime: array (seed, n)}."""
    data = {}
    for name in REGIMES_SHOWN:
        run_data = simulate(name)
        trains, dt, t_end = (run_data['trains_' + population],
                             run_data['dt'], run_data['t_end'])

        def values(seed):
            return sttc_pairs(trains, STTC_DELTA, T_START, t_end,
                              N_PAIRS[-1], seed, dt)

        reference = np.nanmean(values(SEED))
        rows = [[np.nanmean(v[:n]) for n in N_PAIRS]
                for v in (values(SEED + s) for s in range(1, N_SEEDS + 1))]
        data[name] = np.array(rows) / reference
        print(name, 'done', flush=True)
    return data


def plot(data):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for name in REGIMES_SHOWN:
        ax.errorbar(N_PAIRS, np.nanmean(data[name], axis=0),
                    yerr=np.nanstd(data[name], axis=0), color=COLORS[name],
                    marker='o', markersize=3, lw=1, elinewidth=0.6, capsize=2,
                    label=name)
    ax.axhline(1, color='0.6', lw=0.6, zorder=0)
    ax.set_xscale('log')
    ax.set_xticks([10, 100, 1000, 10000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_title('number of STTC pairs')
    ax.set_xlabel('$N_{pairs}$')
    ax.set_ylabel('relative value')
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    return fig


def make_figure(population):
    """The figure for the E or I neurons, saved as Fig_sttc_pairs_<E|I>."""
    save(plot(run(population)), f'Fig_sttc_pairs_{population}')


if __name__ == '__main__':
    make_figure('E')
