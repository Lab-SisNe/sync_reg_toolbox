# Figure: the regularity of single neurons in the four reference simulations
# (REGIMES of network/run_brunel.py, all with D = 2 ms): distributions
# across the excitatory neurons of
#   A  the coefficient of variation of the interspike intervals (CV_ISI)
#   B  CV2, from consecutive pairs of intervals
#   C  the local variation L_V
# from the spikes after T_START. Neurons with fewer than MIN_SPIKES (20)
# spikes are left out (helpers/trains); the fraction left out in each
# regime is printed.
#
# Run from the repository root:
#   python figures/fig_isi_measures.py
# Writes figures/output/Fig_isi_measures.svg and .pdf.

import matplotlib.pyplot as plt
import numpy as np

from measures.CV2 import cv2_population
from measures.ISI_CV import isi_cv_population
from measures.LV import lv_population
from settings import (COLORS, ORDER, T_START, panel_labels, save, simulate,
                      style)

MEASURES = {'CV': (r'$\mathrm{CV_{ISI}}$', isi_cv_population),
            'CV2': (r'$\mathrm{CV_2}$', cv2_population),
            'LV': (r'$L_V$', lv_population)}   # name: (axis label, function)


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


def plot(values):
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.6))
    colors = [(COLORS[name], 0.3) for name in ORDER]
    for ax, (key, (label, _)) in zip(axes, MEASURES.items()):
        kept = [values[name][key][np.isfinite(values[name][key])]
                for name in ORDER]
        ax.violinplot(kept, facecolor=colors, linecolor=colors)
        ax.set_xticks(range(1, len(ORDER) + 1), ORDER)
        ax.set_ylabel(label)
        style(ax)
    fig.tight_layout(w_pad=1.5)
    panel_labels(fig, axes, 'ABC', same_height=True)
    return fig


if __name__ == '__main__':
    values = {name: measure(name) for name in ORDER}
    for name in ORDER:
        print(f"{name}: " + ', '.join(f"median {key} {np.nanmedian(v):.2f}"
                                      for key, v in values[name].items())
              + f", {100 * left_out(values[name]):.1f}% of the neurons "
              "left out")
    save(plot(values), 'Fig_isi_measures')
