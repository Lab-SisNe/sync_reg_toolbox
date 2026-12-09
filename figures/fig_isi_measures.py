# Figure: the regularity of single neurons in the four reference simulations
# (REGIMES of sync_reg_toolbox/network/run_brunel.py, all with D = 2 ms):
# distributions across the excitatory neurons of
#   A  the coefficient of variation of the interspike intervals (CV_ISI)
#   B  CV2, from consecutive pairs of intervals
#   C  the local variation L_V
# from the spikes after T_START. Neurons with fewer than MIN_SPIKES (20) spikes
# are left out (sync_reg_toolbox/helpers/trains). The script prints the mean
# and standard deviation of the three measures over Poisson trains with 3 to 50
# spikes (theory: 1), then the fraction of neurons left out in each regime.
#
# Run from the repository root:
#   python figures/fig_isi_measures.py
# Writes figures/output/Fig_isi_measures.svg and .pdf.

import matplotlib.pyplot as plt
import numpy as np

from sync_reg_toolbox.measures.CV2 import cv2_population
from sync_reg_toolbox.measures.ISI_CV import isi_cv_population
from sync_reg_toolbox.measures.LV import lv_population
from settings import (COLORS, ORDER, SEED, T_START, panel_labels, save,
                      simulate, style)

MEASURES = {'CV': (r'$\mathrm{CV_{ISI}}$', isi_cv_population),
            'CV2': (r'$\mathrm{CV_2}$', cv2_population),
            'LV': (r'$L_V$', lv_population)}   # name: (axis label, function)
POISSON_SPIKES = (3, 5, 10, 20, 50)     # spikes per train in the Poisson check
POISSON_TRAINS = 100_000                # trains per number of spikes


def measure(name):
    """The value of every E neuron, per measure: NaN for the neurons with
    fewer than MIN_SPIKES spikes, the same in every measure."""
    data = simulate(name)
    return {key: f(data['trains_E'], T_START, dt=data['dt'])
            for key, (_, f) in MEASURES.items()}


def left_out(values):
    """Fraction of the neurons left out (NaN) in the values of one
    regime."""
    return np.mean(np.isnan(values['CV']))


def poisson_check(rng):
    """Mean and standard deviation of every measure over POISSON_TRAINS
    Poisson trains of n spikes, for each n in POISSON_SPIKES, all trains
    kept (min_spikes=3): {n: {key: (mean, sd)}}. The intervals are
    exponential with unit mean; the measures do not depend on the time
    unit."""
    table = {}
    for n in POISSON_SPIKES:
        trains = list(np.cumsum(rng.exponential(1.0, (POISSON_TRAINS, n)),
                                axis=1))
        table[n] = {}
        for key, (_, f) in MEASURES.items():
            v = f(trains, min_spikes=3)
            table[n][key] = (np.mean(v), np.std(v))
    return table


def plot(values):
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.6))
    colors = [(COLORS[name], 0.3) for name in ORDER]
    for ax, (key, (label, _)) in zip(axes, MEASURES.items()):
        kept = [values[name][key][np.isfinite(values[name][key])]
                for name in ORDER]
        # bars at the minimum, median and maximum; the median in full color
        parts = ax.violinplot(kept, showmedians=True, facecolor=colors,
                              linecolor=colors)
        parts['cmedians'].set_color([COLORS[name] for name in ORDER])
        parts['cmedians'].set_linewidth(1.5)
        ax.set_xticks(range(1, len(ORDER) + 1), ORDER)
        ax.set_ylabel(label)
        style(ax)
    fig.tight_layout(w_pad=1.5)
    panel_labels(fig, axes, 'ABC', same_height=True)
    return fig


if __name__ == '__main__':
    print(f"Poisson trains, mean +- SD over {POISSON_TRAINS} trains "
          "(theory: 1)")
    print('spikes' + ''.join(f"{key:>14}" for key in MEASURES))
    for n, row in poisson_check(np.random.default_rng(SEED)).items():
        print(f"{n:6d}" + ''.join(f"{m:8.2f} +- {s:.2f}"
                                  for m, s in row.values()))
    print()
    values = {name: measure(name) for name in ORDER}
    for name in ORDER:
        print(f"{name}: " + ', '.join(f"median {key} {np.nanmedian(v):.2f}"
                                      for key, v in values[name].items())
              + f", {100 * left_out(values[name]):.1f}% of the neurons "
              "left out")
    save(plot(values), 'Fig_isi_measures')
