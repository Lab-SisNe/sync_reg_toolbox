# Figure: the local variation L_V against three other measures of
# irregularity, for every run of a (g, eta) grid (network/grid.py, measures
# of grid_metrics.py), each colored by its mean pairwise STTC:
#   A  L_V against the mean firing rate
#   B  L_V against the CV of the interspike intervals
#   C  L_V against CV2
# Quiescent runs are left out.
#
# Run from the repository root:
#   python figures/fig_grid_lv_sttc.py              (GRID_DIR; --grid: other)
# Writes figures/output/Fig_grid_lv_sttc.svg and .pdf (with a suffix for
# another grid).

import argparse

import matplotlib.pyplot as plt

import grid_metrics as gr
from settings import panel_labels, save, style

# x axis of each panel: field of grid_metrics, label, limits and ticks
PANELS = [('rate', r'$r$ (Hz)', (0, 400), None),
          ('cv', r'$\mathrm{CV_{ISI}}$', (0, 1.2), (0, 0.6, 1.2)),
          ('cv2', r'$\mathrm{CV_2}$', (0, 1), None)]
CMAP = 'RdYlBu_r'


def plot(m):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0), sharey=True)
    active = m['rate'] >= gr.RATE_Q
    for ax, (key, label, xlim, xticks) in zip(axes, PANELS):
        image = ax.scatter(m[key][active], m['lv'][active],
                           c=m['sttc'][active], s=10, cmap=CMAP, vmin=-1,
                           vmax=1, clip_on=False)
        ax.set_xlim(*xlim)
        if xticks is not None:
            ax.set_xticks(xticks)
        ax.set_ylim(0, 1)
        ax.set_xlabel(label)
        style(ax)
    axes[0].set_ylabel('$L_V$')
    fig.tight_layout(w_pad=1.5)
    bar = fig.colorbar(image, ax=axes, ticks=(-1, 0, 1), aspect=15, pad=0.02)
    bar.set_label('STTC')
    panel_labels(fig, axes, 'ABC', same_height=True)
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='L_V against rate, CV and CV2 over a (g, eta) grid, '
                    'colored by STTC')
    parser.add_argument('--grid', default=gr.GRID_DIR,
                        help=f'folder of the grid, default {gr.GRID_DIR}')
    args = parser.parse_args()
    save(plot(gr.read_metrics(args.grid)),
         f'Fig_grid_lv_sttc{gr.suffix(args.grid)}')
