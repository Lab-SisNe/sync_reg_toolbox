# Figure: the four anchor regimes of the Brunel network (REGIMES of
# network/run_brunel.py, all with D = 2 ms), one column per regime:
#   A  spike raster of the first 100 excitatory neurons
#   B  rate of the excitatory population, in bins of dt (light) and 1 ms
#   C  histogram of the interspike intervals of all excitatory neurons
#   D  power spectral density of the excitatory rate (bins of dt)
# Spikes from T_START on; the raster and rate windows start at
# RASTER_START and span a few cycles of each regime.
#
# Run from the repository root:
#   python figures/fig_regimes.py
# Writes figures/output/Fig_regimes.svg and .pdf.

import matplotlib.pyplot as plt
import numpy as np
from brian2 import ms
from matplotlib.ticker import FuncFormatter, MaxNLocator

from measures.ISI_hist import pooled_isis
from measures.PSD import psd
from measures.pop_rate import binned_rate
from network.run_brunel import REGIMES
from settings import (COLORS, ORDER, RASTER_START, SEGMENT, T_START,
                      panel_labels, save, simulate, style)

N_RASTER = 100             # neurons in the raster
# per regime: length of the raster and rate window (ms), upper limit of the
# rate axis (Hz), and ISI histogram range and bin (ms; ISIs are whole
# numbers of dt, so the bins are too)
COLUMNS = {'AR': dict(window=20, r_max=1000, isi_max=20, isi_bin=0.2),
           'AI': dict(window=100, r_max=200, isi_max=200, isi_bin=2.0),
           'SI': dict(window=100, r_max=200, isi_max=100, isi_bin=1.0),
           'SR': dict(window=20, r_max=2000, isi_max=10, isi_bin=0.1)}


def analyse(name):
    """Raster spikes, rates, pooled ISIs and PSD of the E population."""
    data = simulate(name)
    trains, dt, t_end = data['trains_E'], data['dt'], data['t_end']
    t_fine, r_fine = binned_rate(trains, dt, T_START, t_end, dt=dt)
    t_ms, r_ms = binned_rate(trains, 1e-3, T_START, t_end, dt=dt)
    f, S = psd(r_fine, dt, SEGMENT)
    return dict(raster=trains[:N_RASTER], t_fine=t_fine, r_fine=r_fine,
                t_ms=t_ms, r_ms=r_ms, f=f, S=S,
                isi=pooled_isis(trains, T_START, dt=dt))


def plot(results):
    fig, axes = plt.subplots(4, 4, figsize=(7.8, 6.1))
    for col, name in enumerate(ORDER):
        res, opt, color = results[name], COLUMNS[name], COLORS[name]
        ax_raster, ax_rate, ax_isi, ax_psd = axes[:, col]
        t0 = RASTER_START * 1e3
        t1 = t0 + opt['window']

        # A: raster, time in ms
        for k, ts in enumerate(res['raster']):
            ts = ts[(ts * 1e3 >= t0) & (ts * 1e3 < t1)] * 1e3
            ax_raster.plot(ts, np.full(len(ts), k), 'o', color=color,
                           markersize=1, markeredgewidth=0)
        ax_raster.set_ylim(0, N_RASTER)
        g, eta = REGIMES[name]['g'], REGIMES[name]['eta']
        D = float(REGIMES[name]['D'] / ms)
        ax_raster.set_title(f'{name}\n$g$ = {g:g}, $\\eta$ = {eta:g}, '
                            f'$D$ = {D:g} ms', color=color)

        # B: rate of the E population
        for t_m, r, kw in ((res['t_fine'], res['r_fine'], dict(alpha=0.3)),
                           (res['t_ms'], res['r_ms'], dict(lw=1))):
            show = (t_m * 1e3 >= t0) & (t_m * 1e3 < t1)
            ax_rate.plot(t_m[show] * 1e3, r[show], color=color, **kw)
        ax_rate.set_ylim(0, opt['r_max'])
        for ax in (ax_raster, ax_rate):
            ax.set_xlim(t0, t1)
            ax.set_xticks(np.linspace(t0, t1, 3))
            ax.set_xlabel('t (ms)')

        # C: ISI histogram (probability density), ISIs in ms; edges between
        # multiples of dt = 0.1 ms
        bins = np.arange(0, opt['isi_max'] + opt['isi_bin'], opt['isi_bin'])
        ax_isi.hist(res['isi'] * 1e3, bins=bins + 0.05, density=True,
                    color=color)
        ax_isi.set_xlim(0, opt['isi_max'])
        ax_isi.set_xticks(np.linspace(0, opt['isi_max'], 3))
        ax_isi.yaxis.set_major_locator(MaxNLocator(3))
        ax_isi.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}'))
        ax_isi.set_xlabel('ISI (ms)')

        # D: PSD of the E rate
        ax_psd.loglog(res['f'][1:], res['S'][1:], color=color, lw=0.8)
        ax_psd.set_xlim(1, 500)
        ax_psd.set_ylim(1e-4, 1e5)
        ax_psd.set_xlabel('f (Hz)')

        for ax in axes[:, col]:
            style(ax)

    axes[0, 0].set_ylabel('neuron')
    axes[1, 0].set_ylabel('r (Hz)')
    axes[2, 0].set_ylabel('density (ms$^{-1}$)')
    axes[3, 0].set_ylabel('PSD (Hz$^2$/Hz)')
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    panel_labels(fig, axes[:, 0], 'ABCD')
    return fig


if __name__ == '__main__':
    save(plot({name: analyse(name) for name in ORDER}), 'Fig_regimes')
