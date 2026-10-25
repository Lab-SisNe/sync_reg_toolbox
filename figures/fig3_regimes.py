# Figure: the four regimes of the Brunel network (Brunel 2000, Fig. 8),
# one column per regime (SR, SI fast, AI, SI slow):
#   A  spike raster of 100 neurons
#   B  instantaneous population rate of the whole network (bins of dt)
#   C  histogram of the interspike intervals of all neurons
#   D  power spectral density of the population rate
#
# The same figure is made with each version of the network:
#   v1    network/run_brunel.py       (each pair connected with probability
#                                      epsilon)
#   v2    network/run_brunel_v2.py    (fixed in-degree, no autapses)
#   nest  network/run_brunel_nest.py  (the v2 network simulated with NEST)
#
# Run from the repository root:
#   python figures/fig3_regimes.py          (all versions)
#   python figures/fig3_regimes.py nest     (one or more versions)
# Writes figures/Fig3_regimes_<version>.pdf and .png.

import importlib
import os
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import second
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, \
    NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from network.run_brunel_v2 import REGIMES
from measures.ISI_hist import pooled_isi_monitor
from measures.PLV import network_spikes
from measures.PSD import psd
from measures.pop_rate import binned_rate_monitor

FONTSIZE = 8
plt.rcParams.update({'font.size': FONTSIZE, 'axes.labelsize': FONTSIZE,
                     'xtick.labelsize': FONTSIZE, 'ytick.labelsize': FONTSIZE})

DT = 1e-4                  # s, time step of the simulation
T_START = 0.2              # s, initial transient left out of the analysis
N_RASTER = 100             # neurons in the raster

# column title; length of the raster and rate window (ms, from t = 1000
# ms), a few cycles of each rhythm (625 Hz in SR, ~20 Hz in SI slow);
# ISI histogram range and bin (ms): ISIs are multiples of dt, so the bins
# are multiples of dt too
COLUMNS = {'SR': dict(title='SR', window=20, isi_max=10, isi_bin=0.1),
           'SI_fast': dict(title=r'SI\ fast', window=100, isi_max=100,
                           isi_bin=1.0),
           'AI': dict(title='AI', window=100, isi_max=100, isi_bin=1.0),
           'SI_slow': dict(title=r'SI\ slow', window=300, isi_max=500,
                           isi_bin=5.0)}
T_WINDOW = 1000            # ms, start of the raster and rate window

# module of each version, imported when used (NEST is only needed for
# 'nest')
NETWORKS = {'v1': 'network.run_brunel', 'v2': 'network.run_brunel_v2',
            'nest': 'network.run_brunel_nest'}


def style(ax):
    for spine in ('right', 'top'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE)


def row_labels(fig, axes, pad=0.01):
    """Letters A, B, ... at the top left of each row, aligned on the left
    edge of the first column (including its tick and axis labels)."""
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    boxes = [to_fig.transform(ax.get_tightbbox(renderer)) for ax in axes]
    left = min(box[0, 0] for box in boxes) - pad
    for letter, ax in zip('ABCDEFGH', axes):
        top = to_fig.transform(ax.transAxes.transform((0, 1)))[1]
        fig.text(left, top, letter, fontsize=10, fontweight='bold',
                 va='bottom', ha='right')


def simulate(name, version):
    """Spikes (neuron index, time in s) of the whole network in one regime,
    simulated with one version of the network (a key of NETWORKS)."""
    network = importlib.import_module(NETWORKS[version])
    result = network.run_brunel(**REGIMES[name])
    spikes = network_spikes(result)
    return dict(i=np.asarray(spikes.i), t=np.asarray(spikes.t / second),
                N=result['NE'] + result['NI'],
                t_end=float(result['rateE'].t[-1] / second) + DT)


def analyse(sim):
    """Population rate (bins of dt), pooled ISIs and PSD of the rate."""
    spikes = SimpleNamespace(i=sim['i'], t=sim['t'] * second)
    t_m, r = binned_rate_monitor(spikes, sim['N'], DT, T_START, sim['t_end'])
    f, S = psd(r, DT, segment_length=0.4)
    isi = pooled_isi_monitor(spikes, t_start=T_START)
    return dict(t_m=t_m, r=r, f=f, S=S, isi=isi)


def plot(sims):
    fig, axes = plt.subplots(4, 4, figsize=(7.0, 6.0))
    for col, (name, opt) in enumerate(COLUMNS.items()):
        sim = sims[name]
        res = analyse(sim)
        ax_raster, ax_rate, ax_isi, ax_psd = axes[:, col]
        t0, t1 = T_WINDOW, T_WINDOW + opt['window']

        # A: raster of the first N_RASTER neurons, time in ms
        t_ms = sim['t'] * 1e3
        show = (sim['i'] < N_RASTER) & (t_ms >= t0) & (t_ms < t1)
        ax_raster.plot(t_ms[show], sim['i'][show], 'o', color='k',
                       markersize=0.6, markeredgewidth=0)
        ax_raster.set_ylim(-1, N_RASTER)
        ax_raster.set_yticks([0, 50, 100])
        g, eta = REGIMES[name]['g'], REGIMES[name]['eta']
        ax_raster.set_title(rf"$\bf{{{opt['title']}}}$" + '\n'
                            + rf'$g$ = {g:g}, $\eta$ = {eta:g}',
                            fontsize=FONTSIZE)

        # B: population rate of the whole network
        t_rate = res['t_m'] * 1e3
        show = (t_rate >= t0) & (t_rate < t1)
        ax_rate.plot(t_rate[show], res['r'][show], color='k', lw=0.5)
        ax_rate.set_ylim(0, None)
        for ax in (ax_raster, ax_rate):
            ax.set_xlim(t0, t1)
            ax.set_xticks(np.linspace(t0, t1, 3))
            ax.set_xlabel('t (ms)')

        # C: ISI histogram (probability density), ISIs in ms
        isi_ms = res['isi'] * 1e3
        bins = np.arange(0, opt['isi_max'] + opt['isi_bin'], opt['isi_bin'])
        bins = bins + 0.05           # edges between multiples of dt = 0.1 ms
        ax_isi.hist(isi_ms, bins=bins, density=True, color='k')
        ax_isi.set_xlim(0, opt['isi_max'])
        ax_isi.set_xticks(np.linspace(0, opt['isi_max'], 3))
        ax_isi.yaxis.set_major_locator(MaxNLocator(3))
        ax_isi.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}'))
        ax_isi.set_xlabel('ISI (ms)')

        # D: PSD of the population rate
        ax_psd.loglog(res['f'][1:], res['S'][1:], color='k', lw=0.8)
        ax_psd.set_xlim(2, 1000)
        ax_psd.xaxis.set_major_locator(FixedLocator([10, 100, 1000]))
        ax_psd.xaxis.set_major_formatter(FuncFormatter(lambda f, _: f'{f:g}'))
        ax_psd.xaxis.set_minor_formatter(NullFormatter())
        ax_psd.set_xlabel('f (Hz)')

        for ax in axes[:, col]:
            style(ax)

    axes[0, 0].set_ylabel('neuron')
    axes[1, 0].set_ylabel('r (Hz)')
    axes[2, 0].set_ylabel('density (ms$^{-1}$)')
    axes[3, 0].set_ylabel('PSD (Hz$^2$/Hz)')
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    row_labels(fig, axes[:, 0])
    return fig


if __name__ == '__main__':
    for version in sys.argv[1:] or list(NETWORKS):
        fig = plot({name: simulate(name, version) for name in COLUMNS})
        for ext in ('pdf', 'png'):
            path = os.path.join(HERE, f'Fig3_regimes_{version}.{ext}')
            fig.savefig(path, dpi=300, bbox_inches='tight')
            print('saved', path)
        plt.close(fig)
