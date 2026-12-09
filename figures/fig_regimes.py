# Figure: the four reference simulations of the Brunel network (REGIMES of
# sync_reg_toolbox/network/run_brunel.py, all with D = 2 ms), one column per
# regime:
#   A  spike raster of the first 100 excitatory neurons
#   B  rate of the excitatory population, in bins of dt (light) and of
#      1 ms (dark); in SR the dark one in bins of 0.5 ms: the period of its
#      rhythm, ~2.1 ms, is about two bins of 1 ms, so the rate in 1 ms bins
#      alternates between high and low bins (a zig-zag, not the rhythm)
#   C  histogram of the interspike intervals of all excitatory neurons
#   D  power spectral density of the excitatory rate (bins of dt)
# Spikes from T_START on; the raster and rate windows start at
# RASTER_START and span a few cycles of each regime. Every panel has its
# own axis labels, time in s.
#
# Run from the repository root:
#   python figures/fig_regimes.py
# Writes figures/output/Fig_regimes.svg and .pdf.

import matplotlib.pyplot as plt
import numpy as np
from brian2 import ms
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, MaxNLocator

from sync_reg_toolbox.measures.ISI_hist import pooled_isis
from sync_reg_toolbox.measures.PSD import psd
from sync_reg_toolbox.measures.pop_rate import binned_rate
from sync_reg_toolbox.network.run_brunel import REGIMES
from settings import (COLORS, ORDER, PSD_F_MAX, RASTER_START, SEGMENT,
                      T_START, panel_labels, save, simulate, style)

N_RASTER = 100             # neurons in the raster
ISI_BIN = 0.2              # ms, bin of the ISI histograms (ISIs are whole
                           # numbers of dt = 0.1 ms: two values per bin)
RATE_BIN = 1.0             # ms, bin of the dark rate
# per regime: length of the raster and rate window (ms), upper limit of the
# rate axis (Hz), range of the ISI histogram (ms), and bin of the dark rate
# (ms; RATE_BIN unless given: several bins per period of the rhythm)
COLUMNS = {'AR': dict(window=20, r_max=1000, isi_max=20),
           'AI': dict(window=100, r_max=200, isi_max=200),
           'SI': dict(window=100, r_max=200, isi_max=200),
           'SR': dict(window=20, r_max=3000, isi_max=10, rate_bin=0.5)}


def analyse(data, rate_bin=RATE_BIN):
    """Raster spikes, rates (in bins of dt and of rate_bin ms), pooled
    ISIs and PSD of the E population of a run (settings.simulate or
    sync_reg_toolbox.network.grid.load_run)."""
    trains, dt, t_end = data['trains_E'], data['dt'], data['t_end']
    t_fine, r_fine = binned_rate(trains, dt, T_START, t_end, dt=dt)
    t_ms, r_ms = binned_rate(trains, rate_bin * 1e-3, T_START, t_end, dt=dt)
    f, S = psd(r_fine, dt, SEGMENT)
    return dict(raster=trains[:N_RASTER], t_fine=t_fine, r_fine=r_fine,
                t_ms=t_ms, r_ms=r_ms, f=f, S=S,
                isi=pooled_isis(trains, T_START, dt=dt))


def title(name, g, eta, D):
    return f'{name}\ng = {g:.1f}, $\\eta$ = {eta:.1f}, D = {D:.1f} ms'


def draw_column(axes, res, opt, color, label):
    """The four panels of one run, top to bottom, in color; label: the
    title of the column."""
    ax_raster, ax_rate, ax_isi, ax_psd = axes
    t0 = RASTER_START
    t1 = t0 + opt['window'] * 1e-3

    # A: raster
    for k, ts in enumerate(res['raster']):
        ts = ts[(ts >= t0) & (ts < t1)]
        ax_raster.plot(ts, np.full(len(ts), k), 'o', color=color,
                       markersize=2, markeredgewidth=0)
    ax_raster.set_ylim(0, N_RASTER)
    ax_raster.set_title(label, color=color)
    ax_raster.set_ylabel('Neuron index')

    # B: rate of the E population, in bins of dt (light) and of rate_bin
    for t_m, r, kw in ((res['t_fine'], res['r_fine'], dict(alpha=0.3)),
                       (res['t_ms'], res['r_ms'], dict(lw=1))):
        show = (t_m >= t0) & (t_m < t1)
        ax_rate.plot(t_m[show], r[show], color=color, **kw)
    ax_rate.set_ylim(0, opt['r_max'])
    ax_rate.yaxis.set_major_locator(MaxNLocator(2))
    ax_rate.set_ylabel('r (Hz)')
    # two ticks over a few ms, three over 0.1 s
    ticks = 2 if opt['window'] < 50 else 3
    for ax in (ax_raster, ax_rate):
        ax.set_xlim(t0, t1)
        ax.set_xticks(np.linspace(t0, t1, ticks))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.set_xlabel('t (s)')

    # C: ISI histogram (probability density), ISIs in ms; edges between
    # multiples of dt = 0.1 ms
    width = opt.get('isi_bin', ISI_BIN)
    bins = np.arange(0, opt['isi_max'] + width, width)
    ax_isi.hist(res['isi'] * 1e3, bins=bins + 0.05, density=True,
                histtype='stepfilled', color=color)
    ax_isi.set_xlim(0, opt['isi_max'])
    ax_isi.set_xticks(np.linspace(0, opt['isi_max'], 3))
    ax_isi.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
    ax_isi.yaxis.set_major_locator(MaxNLocator(3))
    ax_isi.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}'))
    ax_isi.set_xlabel('ISI (ms)')
    ax_isi.set_ylabel('Density (ms$^{-1}$)')

    # D: PSD of the E rate
    ax_psd.loglog(res['f'][1:], res['S'][1:], color=color, lw=0.8)
    ax_psd.set_xlim(1, PSD_F_MAX)
    ax_psd.set_ylim(1e-4, 1e5)
    ax_psd.set_xlabel('f (Hz)')
    ax_psd.set_ylabel('PSD (Hz$^2$/Hz)')

    for ax in axes:
        style(ax)


def plot(results, columns=None, labels=None, colors=None, letters=True):
    """One column per entry of results ({name: analyse(...)}), with the
    options COLUMNS[name], the title of REGIMES[name] and the color
    COLORS[name] unless given in columns, labels or colors."""
    names = list(results)
    fig, axes = plt.subplots(4, len(names),
                             figsize=(7.8 * len(names) / 4, 6.1),
                             squeeze=False)
    fig.subplots_adjust(wspace=0.75, hspace=0.5)
    for col, name in enumerate(names):
        if labels and name in labels:
            label = labels[name]
        else:
            p = REGIMES[name]
            label = title(name, p['g'], p['eta'], float(p['D'] / ms))
        draw_column(axes[:, col], results[name],
                    (columns or COLUMNS)[name],
                    (colors or COLORS)[name], label)
    if letters:
        panel_labels(fig, axes[:, 0], 'ABCD')
    return fig


if __name__ == '__main__':
    save(plot({name: analyse(simulate(name),
                             COLUMNS[name].get('rate_bin', RATE_BIN))
               for name in ORDER}), 'Fig_regimes')
