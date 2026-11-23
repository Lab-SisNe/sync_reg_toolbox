# Figure: pairwise correlations in the four anchor regimes (REGIMES of
# network/run_brunel.py, all with D = 2 ms), as a function of the time
# scale dt over which spikes are compared:
#   A  mean binned Pearson correlation coefficient (bins of width dt)
#   B  mean spike-time tiling coefficient STTC (tolerance dt)
# over N_PAIRS random pairs of excitatory neurons (the same pairs for every
# dt), after the transient T_START. Formerly the notebook Fig5.ipynb, which
# passed dt in ms to functions that take seconds (and an end time of
# 2000 s): here dt goes from 0.1 to 5 ms, as on its axis.
#
# Each regime is its run of the grid of D = 2 ms (network/grid.py
# regime_run: the stored run, or the same simulation again).
#
# Run from the repository root:
#   python figures/fig5_correlations.py
# Writes figures/output/Fig5_correlations.pdf and .png.

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import second

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'output')      # the figures (PDF and PNG)
sys.path.insert(0, os.path.dirname(HERE))

from measures.STTC import sttc
from measures.pearson import pearson
from network.grid import regime_run
from network.run_brunel import REGIMES

FONTSIZE = 8
plt.rcParams.update({'font.size': FONTSIZE, 'axes.labelsize': FONTSIZE,
                     'xtick.labelsize': FONTSIZE, 'ytick.labelsize': FONTSIZE})

T_START = 0.2              # s, initial transient left out of the analysis
DT_MS = np.linspace(0.1, 5, 50)      # ms: Pearson bin, STTC tolerance
N_PAIRS = 500              # random pairs of excitatory neurons
SEED = 42                  # seed of the pairs, the same for every dt
COLORS = {'SR': 'k', 'AR': '#FFC107', 'AI': 'C0', 'SI': 'C3'}


def sttc_on_grid(result, delta_t, **kwargs):
    """STTC with the spike times compared in whole simulation steps: they
    lie on the grid of the simulation step."""
    step = float(result['spE'].clock.dt / second)
    return sttc(result, delta_t, dt=step, **kwargs)


MEASURES = {'pearson': (pearson, r'mean Pearson $\rho$'),
            'sttc': (sttc_on_grid, 'mean STTC')}


def style(ax):
    for spine in ('right', 'top'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE)


def measure_all():
    """Per regime and measure: the mean over pairs at every dt."""
    curves = {}
    for name in REGIMES:
        result = regime_run(name)
        curves[name] = {key: np.array([
            np.nanmean(f(result, dt*1e-3, t_start=T_START, n_pairs=N_PAIRS,
                         seed=SEED)[0]) for dt in DT_MS])
            for key, (f, _) in MEASURES.items()}
        print(f"{name}: " + ', '.join(
            f"{key} {c[0]:.2f} at {DT_MS[0]:g} ms, {c[-1]:.2f} at "
            f"{DT_MS[-1]:g} ms" for key, c in curves[name].items()),
            flush=True)
    return curves


def plot(curves):
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.1))
    for ax, (key, (_, label)) in zip(axes, MEASURES.items()):
        for name in REGIMES:
            ax.plot(DT_MS, curves[name][key], color=COLORS[name], lw=1.2,
                    label=name, clip_on=False)
        ax.set_xlim(0, DT_MS[-1])
        ax.set_xticks([0, 2.5, 5])
        ax.set_ylim(0, 1)
        ax.set_xlabel(r'$\Delta t$ (ms)')
        ax.set_ylabel(label)
        style(ax)
    axes[0].legend(fontsize=FONTSIZE, frameon=False, ncol=4,
                   loc='lower left', bbox_to_anchor=(0.0, 1.02),
                   handlelength=1.5, columnspacing=1.0)
    fig.tight_layout(w_pad=2.0)
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    boxes = [to_fig.transform(ax.get_tightbbox(renderer)) for ax in axes]
    top = max(box[1, 1] for box in boxes) + 0.02      # above the legend
    for letter, box in zip('AB', boxes):
        fig.text(box[0, 0], top, letter, fontsize=10, fontweight='bold',
                 va='bottom', ha='left')
    return fig


if __name__ == '__main__':
    fig = plot(measure_all())
    for ext in ('pdf', 'png'):
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, f'Fig5_correlations.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print('saved', path)
