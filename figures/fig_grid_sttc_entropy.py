# Figure: mean pairwise STTC of the excitatory neurons against the spectral
# entropy H_S of the network rate, for every run of a (g, eta) grid
# (network/grid.py, measures of grid_metrics.py), each colored by its
# regime on the map of fig_grid_regimes.py. Quiescent runs are left out.
# Dashed: H_S = H_REFERENCE.
#
# Run from the repository root:
#   python figures/fig_grid_sttc_entropy.py         (GRID_DIR; --grid: other)
# Writes figures/output/Fig_grid_sttc_entropy.svg and .pdf (with a suffix
# for another grid).

import argparse

import matplotlib.pyplot as plt

import grid_metrics as gr
from fig_grid_regimes import COLORS, REGIME_NAMES, SIGMA, analyse, run_codes
from settings import ORDER, save, style

H_REFERENCE = 0.7


def plot(m, codes):
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    ax.axvline(H_REFERENCE, color='k', ls='--', lw=0.8, alpha=0.6)
    for name in ORDER:
        sel = codes == REGIME_NAMES.index(name)
        ax.scatter(m['se'][sel], m['sttc'][sel], s=4, color=COLORS[name],
                   label=name, clip_on=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(-1, 1)
    ax.set_xlabel('$H_S$')
    ax.set_ylabel('STTC')
    ax.legend(ncols=4, frameon=False, loc='lower center',
              bbox_to_anchor=(0.5, 1.0), handletextpad=0.1,
              columnspacing=0.8)
    style(ax)
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='STTC against spectral entropy over a (g, eta) grid')
    parser.add_argument('--grid', default=gr.GRID_DIR,
                        help=f'folder of the grid, default {gr.GRID_DIR}')
    args = parser.parse_args()
    m = gr.read_metrics(args.grid)
    codes = run_codes(m, analyse(m, SIGMA))
    save(plot(m, codes), f'Fig_grid_sttc_entropy{gr.suffix(args.grid)}')
