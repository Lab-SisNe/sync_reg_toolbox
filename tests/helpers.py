# Shared helpers for the tests: synthetic spike trains with known
# statistics, objects that look like the Brian 2 monitors and like the dict
# returned by run_brunel (so that every function can be tested without
# simulating the network), and the plot style of the figures in figures/.

import os
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter
from brian2 import Hz, mV, second

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUTPUT = os.path.join(ROOT, 'tests', 'output')

DT = 1e-4                                   # s, time step of run_brunel
COLORS = ['C0', '#FFC107', 'C3', 'k']       # same order as in figures/
FONTSIZE = 8


# --- synthetic spike trains -------------------------------------------------

def on_grid(ts, dt=DT):
    """Spike times rounded to the simulation grid and sorted."""
    return np.sort(np.round(np.asarray(ts) / dt) * dt)


def poisson(rate, t_end, rng, t_start=0.0):
    """Homogeneous Poisson spike train (s) with the given rate (Hz)."""
    n = rng.poisson(rate * (t_end - t_start))
    return np.sort(rng.uniform(t_start, t_end, n))


def gamma_process(k, rate, t_end, rng):
    """Renewal spike train with gamma-distributed intervals of order k and
    mean 1/rate: k = 1 is Poisson, larger k is more regular. Its ISI CV is
    1/sqrt(k) and its L_V is 3/(2k+1)."""
    isi = rng.gamma(k, 1 / (k * rate), int(2 * rate * t_end) + 20)
    ts = np.cumsum(isi) - rng.uniform(0, isi[0])     # random start phase
    return ts[(ts >= 0) & (ts < t_end)]


def modulated_poisson(rate, m, f, t_end, rng):
    """Poisson train with rate(t) = rate * (1 + m cos(2 pi f t)) (Hz, m <=
    1), by thinning a Poisson train of rate rate * (1 + m)."""
    ts = poisson(rate * (1 + m), t_end, rng)
    keep = rng.random(ts.size) < (1 + m * np.cos(2 * np.pi * f * ts)) / (1 + m)
    return ts[keep]


def shared_spikes(n_cells, rate, c, t_end, rng, jitter=0.0):
    """n_cells Poisson spike trains of the given rate (Hz) that share a
    fraction c of their spikes: a common Poisson train of rate c * rate is
    copied into every cell (each copy shifted by Gaussian jitter of std
    jitter, in s), plus independent spikes at rate (1 - c) * rate."""
    common = poisson(c * rate, t_end, rng)
    trains = []
    for _ in range(n_cells):
        copy = common + jitter * rng.standard_normal(common.size)
        own = poisson((1 - c) * rate, t_end, rng)
        ts = np.concatenate([copy, own])
        trains.append(on_grid(ts[(ts >= 0) & (ts < t_end)]))
    return trains


def spike_monitor(trains, dt=DT):
    """Object like a Brian SpikeMonitor (.i, .t with units, .clock.dt) for
    a list of spike-time arrays, one per neuron (neuron n = trains[n])."""
    i = np.concatenate([np.full(len(ts), n) for n, ts in enumerate(trains)]
                       + [np.zeros(0, int)])
    t = np.concatenate(list(trains) + [np.zeros(0)])
    return SimpleNamespace(i=i.astype(int), t=t * second,
                           clock=SimpleNamespace(dt=dt * second))


def rate_monitor(trains, t_end, dt=DT):
    """Object like a Brian PopulationRateMonitor (.t, .rate with units,
    .clock.dt): spikes per time step / (number of neurons * dt)."""
    n_steps = int(round(t_end / dt))
    k = np.round(np.concatenate(list(trains) + [np.zeros(0)]) / dt)
    k = k[(k >= 0) & (k < n_steps)].astype(int)
    rate = np.bincount(k, minlength=n_steps) / (len(trains) * dt)
    return SimpleNamespace(t=np.arange(n_steps) * dt * second,
                           rate=rate * Hz,
                           clock=SimpleNamespace(dt=dt * second))


def state_monitor(v, dt=DT):
    """Object like a Brian StateMonitor of v (.t, .v with units, .record,
    .clock.dt) for an array of membrane potentials (mV) of shape
    (n_cells, n_samples), sampled at t = 0, dt, 2 dt, ..."""
    v = np.asarray(v, dtype=float)
    return SimpleNamespace(t=np.arange(v.shape[1]) * dt * second, v=v * mV,
                           record=np.arange(v.shape[0]),
                           clock=SimpleNamespace(dt=dt * second))


def fake_result(trains_E, trains_I, t_end, dt=DT, **extra):
    """Dict like the one returned by run_brunel, built from synthetic E and
    I spike trains (times on the dt grid, in [0, t_end)). Membrane
    potentials go in extra, as vE=state_monitor(...), vI=..."""
    result = dict(spE=spike_monitor(trains_E, dt),
                  spI=spike_monitor(trains_I, dt),
                  rateE=rate_monitor(trains_E, t_end, dt),
                  rateI=rate_monitor(trains_I, t_end, dt),
                  NE=len(trains_E), NI=len(trains_I), g=5.0)
    result.update(extra)
    return result


# --- plot style of figures/ -------------------------------------------------

def style(axes):
    """Small labels and no top/right spines, as in the notebooks."""
    for ax in np.atleast_1d(axes).ravel():
        for spine in ('right', 'top'):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis='both', which='both', labelsize=FONTSIZE)
        # no labels on the minor ticks of logarithmic axes
        for axis, scale in ((ax.xaxis, ax.get_xscale()),
                            (ax.yaxis, ax.get_yscale())):
            if scale == 'log':
                axis.set_minor_formatter(NullFormatter())
        ax.xaxis.label.set_size(FONTSIZE)
        ax.yaxis.label.set_size(FONTSIZE)
        ax.title.set_size(FONTSIZE)


def panels(n, width=1.8, height=1.5, **kwargs):
    """Figure with n panels in a row, sized like the notebook panels."""
    fig, axes = plt.subplots(1, n, figsize=(width * n, height),
                             squeeze=False, **kwargs)
    plt.subplots_adjust(wspace=0.8)
    return fig, axes[0]


def legend(ax, ncol=1):
    """Legend above the panel (and above its title, if it has one), as in
    the notebooks. Call it after setting the title."""
    y = 1.12 if ax.get_title() else 1.0
    ax.legend(fontsize=FONTSIZE, frameon=False, ncol=ncol, loc='lower center',
              bbox_to_anchor=(0.5, y), handlelength=1.5, columnspacing=1)


def raster(ax, trains, color='k', t_scale=1e3):
    """Spike raster as small dots, as in the notebooks (time in ms)."""
    for n, ts in enumerate(trains):
        ax.plot(np.asarray(ts) * t_scale, np.full(len(ts), n), 'o',
                color=color, markersize=1)


def save(fig, name):
    """Save the figure to tests/output/<name>.png."""
    os.makedirs(OUTPUT, exist_ok=True)
    path = os.path.join(OUTPUT, name + '.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"all checks passed, figure saved to {path}")
