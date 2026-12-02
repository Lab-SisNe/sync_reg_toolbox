# Figure: sensitivity of three measures to controlled perturbations of the
# recorded data, in the AI and SI anchor regimes of the Brunel network
# (REGIMES of network/run_brunel.py, D = 2 ms), for the excitatory neurons:
#   mean pairwise STTC (window STTC_DELTA), median L_V and spectral entropy
#   H_S of the population rate, each relative to its value on the
#   unperturbed data
#   A  random deletion of a fraction p of the spikes
#   B  independent Gaussian jitter of every spike time (s.d. sigma_jitter)
#   C  random subsampling of N_obs recorded neurons
#   D  duration T of the observation window, starting at T_START
#
# Only the recorded spikes or the analysis are modified. Each perturbation
# is repeated with N_SEEDS seeds (which spikes are deleted, the jitter, the
# neurons sampled): points are the mean over seeds, whiskers +-1 s.d. (none
# in D, which has no randomness). The STTC pairs are drawn with SEED, the
# same for every perturbation. Spike times on the simulation grid are
# compared in whole steps (dt); jittered ones are not on the grid.
# fig_perturbations_I.py makes the same figure for the inhibitory neurons.
#
# Run from the repository root:
#   python figures/fig_perturbations_E.py
# Writes figures/output/Fig_perturbations_E.svg and .pdf.

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullLocator

from helpers.trains import draw_pairs, window
from measures.LV import lv_population
from measures.PSD import psd
from measures.STTC import sttc
from measures.pop_rate import binned_rate
from measures.spectral_entropy import spectral_entropy
from settings import (COLORS, ENTROPY_RANGE, N_PAIRS, SEED, SEGMENT, SIMTIME,
                      STTC_DELTA, T_START, panel_labels, save, simulate,
                      style)

REGIMES_SHOWN = ('AI', 'SI')
N_SEEDS = 10               # repetitions of each perturbation, seeds 0 .. 9
# measure: label, line style and marker
MEASURES = {'sttc': dict(label='STTC', ls='-', marker='o'),
            'lv': dict(label='$L_V$', ls='--', marker='s'),
            'hs': dict(label='$H_S$', ls=':', marker='^')}
P_DELETE = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
SIGMA_JITTER = np.array([0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]) * 1e-3   # s
N_OBS = np.array([10, 30, 100, 300, 1000, 3000])  # and the whole population
T_OBS = np.arange(0.3, SIMTIME - T_START + 1e-9, 0.3)                  # s
YLIM = {'A': (-2.0, 4.0), 'B': (-4, 2.5), 'C': (-6, 6.0), 'D': (-6, 1.5)}


def pairs_of(neurons):
    """All pairs of the neurons if there are at most N_PAIRS of them, else
    N_PAIRS random pairs of distinct neurons drawn with SEED."""
    n = len(neurons)
    if n * (n - 1) // 2 <= N_PAIRS:
        return np.column_stack([neurons[a] for a in np.triu_indices(n, k=1)])
    return np.array([neurons[pair] for pair in draw_pairs(n, N_PAIRS, SEED)])


def measures(trains, neurons, pairs, t0, t1, step, on_grid=True):
    """Mean STTC of the pairs, median L_V of the neurons and H_S of their
    population rate in bins of step (the simulation step), from the spikes
    in [t0, t1). With on_grid, the spike times lie on the grid of step and
    are compared in whole steps."""
    dt = step if on_grid else None
    windowed = {k: window(trains[k], t0, t1, dt) for k in np.unique(pairs)}
    values = [sttc(windowed[a], windowed[b], STTC_DELTA, t0, t1, dt)
              for a, b in pairs if len(windowed[a]) and len(windowed[b])]
    sttc_mean = np.mean(values) if values else np.nan

    observed = [trains[k] for k in neurons]
    lv_median = np.nanmedian(lv_population(observed, t0, t1, dt))

    _, r = binned_rate(observed, step, t0, t1, dt)
    f, S = psd(r, step, min(SEGMENT, len(r) * step))
    hs = spectral_entropy(f, S, *ENTROPY_RANGE)
    return np.array([sttc_mean, lv_median, hs])


def perturbations(trains, step, t_end, seed):
    """Measures (one row per x value, columns as in MEASURES) of the four
    perturbations with one seed, relative to the unperturbed data."""
    rng = np.random.default_rng(seed)
    N = len(trains)
    everyone = np.arange(N)
    pairs = pairs_of(everyone)
    reference = measures(trains, everyone, pairs, T_START, t_end, step)
    out = {}

    # A: delete each spike independently with probability p
    out['A'] = [measures([ts[rng.random(len(ts)) >= p] for ts in trains],
                         everyone, pairs, T_START, t_end, step)
                for p in P_DELETE]

    # B: Gaussian jitter (spikes jittered out of the window are dropped);
    # the times are no longer on the grid
    out['B'] = [measures([np.sort(ts + rng.normal(0, sigma, len(ts)))
                          for ts in trains], everyone, pairs, T_START, t_end,
                         step, on_grid=False)
                for sigma in SIGMA_JITTER]

    # C: N_obs random neurons; STTC on pairs of observed neurons only
    out['C'] = []
    for n_obs in np.append(N_OBS[N_OBS < N], N):
        neurons = np.sort(rng.choice(N, n_obs, replace=False))
        out['C'].append(measures(trains, neurons, pairs_of(neurons), T_START,
                                 t_end, step))

    # D: window of duration T starting at T_START
    out['D'] = [measures(trains, everyone, pairs, T_START, T_START + T, step)
                for T in T_OBS]

    return {key: np.array(rows) / reference for key, rows in out.items()}


def run(population):
    """Relative measures, {regime: {panel: array (seed, x, measure)}}."""
    data = {}
    for name in REGIMES_SHOWN:
        run_data = simulate(name)
        trains = run_data['trains_' + population]
        runs = [perturbations(trains, run_data['dt'], run_data['t_end'], seed)
                for seed in range(N_SEEDS)]
        data[name] = {key: np.array([r[key] for r in runs])
                      for key in 'ABCD'}
        print(name, 'done', flush=True)
    return data


def plot(data, n_neurons):
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.46))
    axes = axes.ravel()
    n_obs = np.append(N_OBS[N_OBS < n_neurons], n_neurons)
    # title, x values, x label, x scale and x ticks (None: automatic)
    panels = [('Random spike deletion', P_DELETE, '$p$', 'linear', None),
              ('Temporal jitter', SIGMA_JITTER * 1e3,
               r'$\sigma_{jitter}$ (ms)', 'log', [0.1, 0.5, 2, 10]),
              ('Neuronal subsampling', n_obs, r'$N_{obs}$', 'log',
               [10, 100, 1000, 10000]),
              ('Observation window duration', T_OBS * 1e3, '$T$ (ms)',
               'linear', [0, 2500, 5000])]
    for ax, key, (title, x, xlabel, xscale, xticks) in zip(axes, 'ABCD',
                                                           panels):
        for name in REGIMES_SHOWN:
            values = data[name][key]
            mean = np.nanmean(values, axis=0)
            sd = np.nanstd(values, axis=0)
            for k, (measure, ms) in enumerate(MEASURES.items()):
                # no whiskers in D, where every seed gives the same values
                ax.errorbar(x, mean[:, k],
                            yerr=None if key == 'D' else sd[:, k],
                            color=COLORS[name], ls=ms['ls'],
                            marker=ms['marker'], markersize=3, lw=1,
                            elinewidth=0.6, capsize=2,
                            label=f"{name}, {ms['label']}")
        ax.axhline(1, color='0.6', lw=0.6, zorder=0)
        ax.set_xscale(xscale)
        if xticks is not None:
            ax.set_xticks(xticks)
        ax.set_ylim(*YLIM[key])
        #ax.yaxis.set_major_locator(MultipleLocator(1.0 if key == 'B' else 0.5))
        ax.yaxis.set_major_locator(MultipleLocator(2))
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() == 'log':
                axis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
                axis.set_minor_locator(NullLocator())
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Relative value')
        style(ax)

    # one column per measure, one row per regime
    handles, labels = axes[0].get_legend_handles_labels()
    n = len(MEASURES)
    order = [r * n + k for k in range(n) for r in range(len(REGIMES_SHOWN))]
    fig.legend([handles[j] for j in order], [labels[j] for j in order],
               ncol=n, loc='upper center', bbox_to_anchor=(0.5, 0.0),
               frameon=False)
    fig.tight_layout(h_pad=1.5, w_pad=1.5)
    panel_labels(fig, axes, 'ABCD')
    return fig


def make_figure(population):
    """The figure for the E or I neurons, saved as Fig_perturbations_<E|I>."""
    data = run(population)
    n_neurons = len(simulate(REGIMES_SHOWN[0])['trains_' + population])
    save(plot(data, n_neurons), f'Fig_perturbations_{population}')


if __name__ == '__main__':
    make_figure('E')
