# Figure: pairwise correlations in the four anchor regimes (REGIMES of
# network/run_brunel.py, all with D = 2 ms), as a function of the time
# scale over which spikes are compared:
#   A  mean binned Pearson correlation coefficient, bins of width Delta t
#   B  mean spike-time tiling coefficient STTC, coincidence window Delta
# over N_PAIRS random pairs of excitatory neurons, drawn with SEED, from
# the spikes after T_START. Spike times lie on the simulation grid, so both
# are computed in whole steps (dt).
#
# Run from the repository root:
#   python figures/fig_correlations.py
# Writes figures/output/Fig_correlations.svg and .pdf.

import matplotlib.pyplot as plt
import numpy as np

from measures.STTC import sttc_pairs
from measures.pearson import pearson_pairs
from settings import (COLORS, DELTA_SWEEP, N_PAIRS, ORDER, SEED, T_START,
                      panel_labels, save, simulate, style)


def curves(name):
    """Mean Pearson rho and STTC over the pairs at every Delta in
    DELTA_SWEEP."""
    data = simulate(name)
    trains, dt, t_end = data['trains_E'], data['dt'], data['t_end']
    rho = [np.nanmean(pearson_pairs(trains, delta, T_START, t_end, N_PAIRS,
                                    SEED, dt)) for delta in DELTA_SWEEP]
    sttc = [np.nanmean(sttc_pairs(trains, delta, T_START, t_end, N_PAIRS,
                                  SEED, dt)) for delta in DELTA_SWEEP]
    print(f'{name}: rho {rho[0]:.2f} .. {rho[-1]:.2f}, '
          f'STTC {sttc[0]:.2f} .. {sttc[-1]:.2f}', flush=True)
    return dict(rho=np.array(rho), sttc=np.array(sttc))


def plot(data):
    fig, axes = plt.subplots(1, 2, figsize=(4.0, 1.4))
    delta_ms = DELTA_SWEEP * 1e3
    for ax, key, xlabel, ylabel, ylim in (
            (axes[0], 'rho', r'Bin width $\Delta t$ (ms)',
             r'$\overline{\rho}$', (0, 1)),
            (axes[1], 'sttc', r'Coincidence window $\Delta$ (ms)',
             r'$\overline{\mathrm{STTC}}$', (-1, 1))):
        for name in ORDER:
            ax.plot(delta_ms, data[name][key], color=COLORS[name], label=name,
                    clip_on=False)
        ax.set_xlim(0, delta_ms[-1])
        ax.set_xticks([0, 10, 20])
        ax.set_ylim(*ylim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        style(ax)
    fig.tight_layout(w_pad=2.0)
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=4, frameon=False,
               loc='lower center', bbox_to_anchor=(0.5, 1.0))
    panel_labels(fig, axes, 'AB', same_height=True)
    return fig


if __name__ == '__main__':
    save(plot({name: curves(name) for name in ORDER}), 'Fig_correlations')
