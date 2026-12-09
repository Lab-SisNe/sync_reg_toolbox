# Figure: the volleys of the two synchronous regimes, SI and SR (REGIMES of
# sync_reg_toolbox/network/run_brunel.py, D = 2 ms), over a window of WINDOW
# from RASTER_START:
#   top     spike raster of the first 100 excitatory neurons
#   bottom  rate of the excitatory population (bins of dt)
# Shaded: the volleys, the peaks of the population rate smoothed by a Gaussian
# kernel (sync_reg_toolbox.measures.pop_rate_kernel), each from where the
# smoothed rate rises above to where it falls below REL_HEIGHT of the peak's
# prominence (scipy.signal.peak_widths).
#
# Run from the repository root:
#   python figures/fig_sr_si_volleys.py
# Writes figures/output/Fig_sr_si_volleys.svg and .pdf.

import matplotlib.pyplot as plt
import numpy as np
from brian2 import ms
from scipy.signal import find_peaks, peak_widths

from sync_reg_toolbox.measures.pop_rate import binned_rate
from sync_reg_toolbox.measures.pop_rate_kernel import kernel_rate
from sync_reg_toolbox.network.run_brunel import REGIMES
from settings import (COLORS, RASTER_START, T_START, panel_labels, save,
                      simulate, style)

N_RASTER = 100             # neurons in the raster
WINDOW = 40e-3             # s, length of the window
MARGIN = 5e-3              # s, around the window, so that volleys on its
                           # edges are found too
REL_HEIGHT = 0.35          # where the width of a volley is measured
PROMINENCE = 0.5           # least prominence of a volley, as a fraction of
                           # the range of the smoothed rate
# per regime: kernel width (s) and shortest time between volleys (s), set
# by the period of its rhythm, and upper limit of the rate axis (Hz)
COLUMNS = {'SI': dict(h=1e-3, min_distance=4e-3, r_max=400),
           'SR': dict(h=0.2e-3, min_distance=1e-3, r_max=3000)}


def volleys(trains, dt, h, min_distance):
    """(t_left, t_right) of the volleys in the window: the peaks of the
    kernel-smoothed rate, and where it crosses REL_HEIGHT of their
    prominence."""
    t, r = kernel_rate(trains, h, dt, RASTER_START - MARGIN,
                       RASTER_START + WINDOW + MARGIN)
    peaks, _ = find_peaks(r, distance=max(1, int(round(min_distance / dt))),
                          prominence=PROMINENCE * (r.max() - r.min()))
    _, _, left, right = peak_widths(r, peaks, rel_height=REL_HEIGHT)
    k = np.arange(len(t))
    return np.interp(left, k, t), np.interp(right, k, t)


def analyse(name):
    data = simulate(name)
    trains, dt = data['trains_E'], data['dt']
    t_m, r = binned_rate(trains, dt, T_START, data['t_end'], dt=dt)
    opt = COLUMNS[name]
    return dict(raster=trains[:N_RASTER], t_m=t_m, r=r,
                volleys=volleys(trains, dt, opt['h'], opt['min_distance']))


def plot(results):
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 4.0))
    t0, t1 = RASTER_START, RASTER_START + WINDOW
    for col, (name, opt) in enumerate(COLUMNS.items()):
        res, color = results[name], COLORS[name]
        ax_raster, ax_rate = axes[:, col]
        for k, ts in enumerate(res['raster']):
            ts = ts[(ts >= t0) & (ts < t1)]
            ax_raster.plot(ts, np.full(len(ts), k), 'o', color=color,
                           markersize=1, markeredgewidth=0)
        ax_raster.set_ylim(0, N_RASTER)
        ax_raster.set_ylabel('Neuron index')
        g, eta = REGIMES[name]['g'], REGIMES[name]['eta']
        D = float(REGIMES[name]['D'] / ms)
        ax_raster.set_title(f'{name}: $g$ = {g:g}, $\\eta$ = {eta:g}, '
                            f'$D$ = {D:g} ms', color=color)

        show = (res['t_m'] >= t0) & (res['t_m'] < t1)
        ax_rate.plot(res['t_m'][show], res['r'][show], color=color, lw=0.8)
        ax_rate.set_ylim(0, opt['r_max'])
        ax_rate.set_ylabel('r (Hz)')

        for ax in (ax_raster, ax_rate):
            for left, right in zip(*res['volleys']):
                ax.axvspan(left, right, color=color, alpha=0.15, lw=0,
                           zorder=0)
            ax.set_xlim(t0, t1)
            ax.set_xlabel('t (s)')
            style(ax)
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    panel_labels(fig, axes.T.ravel(), 'ABCD')
    return fig


if __name__ == '__main__':
    save(plot({name: analyse(name) for name in COLUMNS}), 'Fig_sr_si_volleys')
