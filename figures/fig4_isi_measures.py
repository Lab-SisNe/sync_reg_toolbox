# Figure: the regularity of single neurons in the four anchor regimes
# (REGIMES of network/run_brunel_v2.py, all with D = 2 ms): distributions
# across the excitatory neurons of
#   A  the coefficient of variation of the interspike intervals (CV)
#   B  CV2, from consecutive pairs of intervals
#   C  the local variation L_V
# measured after the transient T_START. Formerly the notebook
# "Fig3 e Fig4.ipynb" (its Fig. 4).
#
# Each regime is its run of the NEST grid of D = 2 ms (network/grid_nest.py
# regime_run: the stored run, or the same simulation again).
#
# Run from the repository root:
#   python figures/fig4_isi_measures.py
# Writes figures/output/Fig4_isi_measures.pdf and .png.

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'output')      # the figures (PDF and PNG)
sys.path.insert(0, os.path.dirname(HERE))

from measures.CV2 import cv2
from measures.ISI_CV import isi_cv
from measures.LV import lv
from network.grid_nest import regime_run
from network.run_brunel_v2 import REGIMES

FONTSIZE = 8
plt.rcParams.update({'font.size': FONTSIZE, 'axes.labelsize': FONTSIZE,
                     'xtick.labelsize': FONTSIZE, 'ytick.labelsize': FONTSIZE})

T_START = 0.2              # s, initial transient left out of the analysis
BINS = np.arange(0, 1.5 + 1e-9, 0.02)    # fine enough to part SR and AR
COLORS = {'SR': 'k', 'AR': '#FFC107', 'AI': 'C0', 'SI': 'C3'}
MEASURES = {'CV': ('CV', isi_cv), 'CV2': ('CV$_2$', cv2),
            'LV': ('$L_V$', lv)}    # name: (axis label, function)


def style(ax):
    for spine in ('right', 'top'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE)


def measure_all():
    """Per regime and measure: the values of the excitatory neurons."""
    values = {}
    for name in REGIMES:
        result = regime_run(name)
        values[name] = {key: f(result, t_start=T_START)[0]
                        for key, (_, f) in MEASURES.items()}
    return values


def plot(values):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
    for ax, (key, (label, _)) in zip(axes, MEASURES.items()):
        for name in REGIMES:
            v = values[name][key]
            ax.hist(v[np.isfinite(v)], bins=BINS, color=COLORS[name],
                    alpha=0.6, label=name)
        ax.set_xlim(BINS[0], BINS[-1])
        ax.set_xlabel(label)
        style(ax)
    axes[0].set_ylabel('neurons')
    axes[0].legend(fontsize=FONTSIZE, frameon=False, ncol=4,
                   loc='lower left', bbox_to_anchor=(0.0, 1.02),
                   handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(w_pad=1.2)
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    boxes = [to_fig.transform(ax.get_tightbbox(renderer)) for ax in axes]
    top = max(box[1, 1] for box in boxes) + 0.02      # above the legend
    for letter, box in zip('ABC', boxes):
        fig.text(box[0, 0], top, letter, fontsize=10, fontweight='bold',
                 va='bottom', ha='left')
    return fig


if __name__ == '__main__':
    values = measure_all()
    for name in REGIMES:
        print(f"{name}: " + ', '.join(f"median {key} {np.nanmedian(v):.2f}"
                                      for key, v in values[name].items()))
    fig = plot(values)
    for ext in ('pdf', 'png'):
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, f'Fig4_isi_measures.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print('saved', path)
