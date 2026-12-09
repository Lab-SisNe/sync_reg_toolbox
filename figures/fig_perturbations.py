# Figure: sensitivity of three measures to controlled perturbations of the
# recorded data, in the AI and SI reference simulations of the Brunel network
# (REGIMES of sync_reg_toolbox/network/run_brunel.py, D = 2 ms), for the
# excitatory (left column of each panel) and the inhibitory neurons (right
# column):
#   mean STTC (window STTC_DELTA) of N_PAIRS pairs of neurons, median L_V
#   of the neurons and spectral entropy H_S of their population rate
#   A  random deletion of a fraction p of the spikes
#   B  independent Gaussian jitter of every spike time (s.d. sigma_jitter)
#   C  random subsampling of N_obs recorded neurons
#   D  duration T of the observation window, starting at T_START
#   E  number of pairs N_pairs the mean STTC is taken over
# L_V and H_S are shown relative to their value on the unperturbed data
# (X / X_0, top row of A-D), the STTC as its difference from it
# (STTC - STTC_0, bottom row of A-D, and E): the mean STTC of AI is close
# to 0, and a ratio to it would swing widely and change sign with small
# changes of the data.
#
# Only the recorded spikes or the analysis are modified. Each perturbation
# is repeated with N_SEEDS seeds (which spikes are deleted, the jitter,
# the neurons sampled): points are the mean over seeds, whiskers +-1 s.d.
# (none in D, which has no randomness). The STTC pairs are drawn with SEED,
# the same for every perturbation; with N_obs neurons, all their pairs if
# there are at most N_PAIRS. Spike times on the simulation grid are
# compared in whole steps (dt); jittered ones are not on the grid. Every
# PSD has Welch segments of SEGMENT with 50% overlap, so in D the window of
# T = SEGMENT gives a single periodogram and a window of T averages
# 2 T / SEGMENT - 1 of them. L_V takes only the neurons with at least
# MIN_SPIKES spikes (sync_reg_toolbox/helpers/trains), fewer when spikes are
# deleted (A), neurons subsampled (C) or the window shortened (D).
#
# In E, for each seed PAIR_COUNTS[-1] random pairs of neurons that fire after
# T_START are drawn (sync_reg_toolbox.measures.STTC.sttc_pairs) and the mean
# STTC of the first n of them is taken for every n in PAIR_COUNTS (the pair
# sets are nested). STTC_0 is the mean of PAIR_COUNTS[-1] pairs drawn with
# SEED; the repetitions use seeds SEED + 1 .. SEED + N_SEEDS.
#
# The measures are stored in data/perturbations.npz, computed when it is
# missing or with --recompute (needed after a change of the settings). The
# values on the unperturbed data and the spread of the mean STTC over the
# draws of n pairs are printed.
#
# As a control for the STTC, every train is shifted circularly within
# [T_START, t_end) by its own random whole number of steps: the spike count
# and the intervals of each neuron are kept (except the one across the edge),
# and the timing relations between neurons are removed, so the mean STTC of
# the N_PAIRS pairs should be close to 0. Its mean and s.d. over N_SEEDS
# shifts are printed (computed on each run, not stored).
#
# Run from the repository root:
#   python figures/fig_perturbations.py
# Writes figures/output/Fig_perturbations.svg and .pdf.

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullLocator

from sync_reg_toolbox.helpers.trains import draw_pairs, window
from sync_reg_toolbox.measures.LV import lv_population
from sync_reg_toolbox.measures.PSD import psd
from sync_reg_toolbox.measures.STTC import sttc, sttc_pairs
from sync_reg_toolbox.measures.pop_rate import binned_rate
from sync_reg_toolbox.measures.spectral_entropy import spectral_entropy
from settings import (COLORS, ENTROPY_RANGE, FONTSIZE, N_PAIRS, SEED,
                      SEGMENT, SIMTIME, STTC_DELTA, T_START, save, simulate,
                      style)

REGIMES_SHOWN = ('AI', 'SI')
POPULATIONS = {'E': 'Excitatory', 'I': 'Inhibitory'}
N_SEEDS = 10               # repetitions of each perturbation
# measure: label, line style and marker
MEASURES = {'sttc': dict(label='STTC', ls='-', marker='o'),
            'lv': dict(label='$L_V$', ls='--', marker='s'),
            'hs': dict(label='$H_S$', ls=':', marker='^')}
P_DELETE = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
SIGMA_JITTER = np.array([0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]) * 1e-3   # s
N_OBS = np.array([10, 30, 100, 300, 1000, 3000])  # and the whole population
T_OBS = np.arange(SEGMENT, SIMTIME - T_START + 1e-9, 0.25)  # s, from one
                                                            # Welch segment
PAIR_COUNTS = np.array([10, 20, 50, 100, 200, 500, 1000, 2000, 5000])
CACHE = 'data/perturbations.npz'


# --- measures ---------------------------------------------------------------

def pairs_of(neurons):
    """All pairs of the neurons if there are at most N_PAIRS of them, else
    N_PAIRS random pairs of distinct neurons drawn with SEED."""
    n = len(neurons)
    if n * (n - 1) // 2 <= N_PAIRS:
        return np.column_stack([neurons[a] for a in np.triu_indices(n, k=1)])
    return np.array([neurons[pair] for pair in draw_pairs(n, N_PAIRS, SEED)])


def mean_sttc(trains, pairs, t0, t1, dt=None):
    """Mean STTC (window STTC_DELTA) of the pairs of trains, from the
    spikes in [t0, t1); pairs with an empty train are left out."""
    windowed = {k: window(trains[k], t0, t1, dt) for k in np.unique(pairs)}
    values = [sttc(windowed[a], windowed[b], STTC_DELTA, t0, t1, dt)
              for a, b in pairs if len(windowed[a]) and len(windowed[b])]
    return np.mean(values) if values else np.nan


def measures(trains, neurons, pairs, t0, t1, step, on_grid=True):
    """Mean STTC of the pairs, median L_V of the neurons and H_S of their
    population rate in bins of step (the simulation step), from the spikes
    in [t0, t1). With on_grid, the spike times lie on the grid of step and
    are compared in whole steps."""
    dt = step if on_grid else None
    sttc_mean = mean_sttc(trains, pairs, t0, t1, dt)

    observed = [trains[k] for k in neurons]
    lv_median = np.nanmedian(lv_population(observed, t0, t1, dt))

    _, r = binned_rate(observed, step, t0, t1, dt)
    f, S = psd(r, step, SEGMENT)
    hs = spectral_entropy(f, S, *ENTROPY_RANGE)
    return np.array([sttc_mean, lv_median, hs])


def perturbations(trains, step, t_end, seed):
    """Measures (one row per x value, columns as in MEASURES) of the
    perturbations A, B and C with one seed."""
    rng = np.random.default_rng(seed)
    N = len(trains)
    everyone = np.arange(N)
    pairs = pairs_of(everyone)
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
    return {key: np.array(rows) for key, rows in out.items()}


def pair_counts(trains, dt, t_end):
    """STTC_0, the mean STTC of PAIR_COUNTS[-1] pairs drawn with SEED, and
    the mean STTC of the first n pairs for every n in PAIR_COUNTS, one row
    per seed SEED + 1 .. SEED + N_SEEDS."""
    def values(seed):
        return sttc_pairs(trains, STTC_DELTA, T_START, t_end,
                          PAIR_COUNTS[-1], seed, dt)

    reference = np.nanmean(values(SEED))
    rows = [[np.nanmean(v[:n]) for n in PAIR_COUNTS]
            for v in (values(SEED + s) for s in range(1, N_SEEDS + 1))]
    return reference, np.array(rows)


def shifted_sttc(trains, dt, t_end):
    """Mean STTC of the N_PAIRS pairs of pairs_of after shifting every
    train circularly within [T_START, t_end) by its own random whole number
    of steps (so the spikes stay on the grid), one value per seed
    0 .. N_SEEDS - 1."""
    n_steps = int(round((t_end - T_START) / dt))
    pairs = pairs_of(np.arange(len(trains)))
    out = []
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(seed)
        shifted = []
        for ts in trains:
            k = np.round((window(ts, T_START, t_end, dt) - T_START) / dt)
            k = (k.astype(int) + rng.integers(n_steps)) % n_steps
            shifted.append(T_START + np.sort(k) * dt)
        out.append(mean_sttc(shifted, pairs, T_START, t_end, dt))
    return np.array(out)


def compute():
    """Measures of every population and regime, as absolute values,
    {'<population>_<regime>_<key>': array}:
        ref        unperturbed data (all neurons, N_PAIRS pairs, whole window)
        A, B, C    (seed, x, measure)
        D          (x, measure)
        E_ref, E   STTC_0 of PAIR_COUNTS[-1] pairs; (seed, n)
    and '<population>_n_obs', the x values of C."""
    out = {}
    for pop in POPULATIONS:
        for name in REGIMES_SHOWN:
            data = simulate(name)
            trains, dt, t_end = (data['trains_' + pop], data['dt'],
                                 data['t_end'])
            everyone = np.arange(len(trains))
            pairs = pairs_of(everyone)
            key = f'{pop}_{name}_'
            out[key + 'ref'] = measures(trains, everyone, pairs, T_START,
                                        t_end, dt)
            runs = [perturbations(trains, dt, t_end, seed)
                    for seed in range(N_SEEDS)]
            for panel in 'ABC':
                out[key + panel] = np.array([r[panel] for r in runs])
            # D: window of duration T starting at T_START
            out[key + 'D'] = np.array([measures(trains, everyone, pairs,
                                                T_START, T_START + T, dt)
                                       for T in T_OBS])
            out[key + 'E_ref'], out[key + 'E'] = pair_counts(trains, dt,
                                                             t_end)
            print(pop, name, 'done', flush=True)
        N = len(simulate(REGIMES_SHOWN[0])['trains_' + pop])
        out[f'{pop}_n_obs'] = np.append(N_OBS[N_OBS < N], N)
    return out


def relative(values, reference):
    """STTC - STTC_0, L_V / L_V0 and H_S / H_S0 (last axis as in
    MEASURES)."""
    return np.concatenate([values[..., :1] - reference[0],
                           values[..., 1:] / reference[1:]], axis=-1)


def report(values):
    """The unperturbed values, the s.d. over the draws of the mean STTC of
    n pairs, and the mean STTC of the circularly shifted trains."""
    for pop in POPULATIONS:
        for name in REGIMES_SHOWN:
            data = simulate(name)
            key = f'{pop}_{name}_'
            sttc0, lv0, hs0 = values[key + 'ref']
            print(f'{pop} {name}: STTC_0 {sttc0:.4f} ({N_PAIRS} pairs), '
                  f"{values[key + 'E_ref']:.4f} ({PAIR_COUNTS[-1]} pairs); "
                  f'L_V0 {lv0:.3f}; H_S0 {hs0:.3f}')
            sd = np.nanstd(values[key + 'E'], axis=0)
            print('   s.d. of the mean STTC of n pairs: '
                  + ', '.join(f'{n}: {s:.4f}' for n, s in
                              zip(PAIR_COUNTS, sd)))
            shift = shifted_sttc(data['trains_' + pop], data['dt'],
                                 data['t_end'])
            print(f'   mean STTC of the shifted trains ({N_SEEDS} seeds): '
                  f'{shift.mean():+.4f} +- {shift.std():.4f} '
                  f'(from {shift.min():+.4f} to {shift.max():+.4f})')


# --- figure -----------------------------------------------------------------

def log_axis(ax, ticks):
    ax.set_xscale('log')
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.xaxis.set_minor_locator(NullLocator())


def errorbars(ax, x, mean, sd, name, measure):
    ms = MEASURES[measure]
    ax.errorbar(x, mean, yerr=sd, color=COLORS[name], ls=ms['ls'],
                marker=ms['marker'], markersize=3, lw=1, elinewidth=0.6,
                capsize=2, label=f"{name}, {ms['label']}")


def perturbation_panel(sub, values, panel, xlabel):
    """Panel A-D: X / X_0 of L_V and H_S (top row) and STTC - STTC_0
    (bottom row), E neurons left, I neurons right."""
    axes = sub.subplots(2, 2, sharex='col', sharey='row')
    for col, (pop, label) in enumerate(POPULATIONS.items()):
        x = {'A': P_DELETE, 'B': SIGMA_JITTER * 1e3,
             'C': values[f'{pop}_n_obs'], 'D': T_OBS}[panel]
        top, bottom = axes[:, col]
        for name in REGIMES_SHOWN:
            v = relative(values[f'{pop}_{name}_{panel}'],
                         values[f'{pop}_{name}_ref'])
            if panel == 'D':
                mean, sd = v, None
            else:
                mean, sd = np.nanmean(v, axis=0), np.nanstd(v, axis=0)
            for k, measure in enumerate(MEASURES):
                ax = bottom if measure == 'sttc' else top
                errorbars(ax, x, mean[:, k], None if sd is None else sd[:, k],
                          name, measure)
        top.axhline(1, color='0.6', lw=0.6, zorder=0)
        bottom.axhline(0, color='0.6', lw=0.6, zorder=0)
        top.set_title(label)
        bottom.set_xlabel(xlabel)
        if panel == 'A':
            bottom.set_xticks([0, 0.25, 0.5])
        elif panel == 'B':
            log_axis(bottom, [0.1, 1, 10])
        elif panel == 'C':
            log_axis(bottom, [t for t in (10, 100, 1000, 10000) if t <= x[-1]])
        else:
            bottom.set_xticks(range(0, 6))
        for ax in (top, bottom):
            style(ax)
    axes[0, 0].set_ylabel('Relative value')
    axes[1, 0].set_ylabel(r'STTC $-$ STTC$_0$')
    return axes


def pairs_panel(sub, values):
    """Panel E: STTC - STTC_0 against the number of pairs."""
    axes = sub.subplots(1, 2, sharey=True)
    for ax, (pop, label) in zip(axes, POPULATIONS.items()):
        for name in REGIMES_SHOWN:
            key = f'{pop}_{name}_'
            v = values[key + 'E'] - values[key + 'E_ref']
            errorbars(ax, PAIR_COUNTS, np.nanmean(v, axis=0),
                      np.nanstd(v, axis=0), name, 'sttc')
        ax.axhline(0, color='0.6', lw=0.6, zorder=0)
        log_axis(ax, [10, 100, 1000, 5000])
        ax.set_title(label)
        ax.set_xlabel('$N_{pairs}$')
        style(ax)
    axes[0].set_ylabel(r'STTC $-$ STTC$_0$')
    return axes


def legend(sub, axes):
    """One entry per regime and measure, taken from the curves of axes: a
    column per measure, a row per regime."""
    handles = {}
    for ax in axes.ravel():
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    labels = [f"{name}, {ms['label']}" for ms in MEASURES.values()
              for name in REGIMES_SHOWN]
    sub.legend([handles[label] for label in labels], labels,
               ncol=len(MEASURES), loc='center', frameon=False)


def plot(values):
    fig = plt.figure(figsize=(7.0, 7.8), layout='constrained')
    top, row_1, row_2, bottom = fig.subfigures(
        4, 1, height_ratios=[0.14, 1, 1, 0.6], hspace=0.04)
    panels = {'A': ('Random spike deletion', '$p$'),
              'B': ('Temporal jitter', r'$\sigma_{jitter}$ (ms)'),
              'C': ('Neuronal subsampling', r'$N_{obs}$'),
              'D': ('Observation window duration', '$T$ (s)')}
    subs = list(row_1.subfigures(1, 2)) + list(row_2.subfigures(1, 2))
    axes = [perturbation_panel(sub, values, panel, xlabel)
            for sub, (panel, (_, xlabel)) in zip(subs, panels.items())]
    legend(top, axes[0])
    columns = [a[0] for a in axes] + [pairs_panel(bottom, values)]
    subs.append(bottom)
    titles = [sub.suptitle(title, fontsize=FONTSIZE) for sub, title in
              zip(subs, [t for t, _ in panels.values()]
                  + ['Number of STTC pairs'])]
    for sub, letter in zip(subs, 'ABCDE'):
        sub.text(0, 0.98, letter, transform=sub.transSubfigure, va='top',
                 ha='left', fontsize=10, fontweight='bold')

    # each panel title centred over its Excitatory and Inhibitory columns,
    # once the layout has placed the axes
    fig.canvas.draw()
    for sub, title, (left, right) in zip(subs, titles, columns):
        x = (left.get_window_extent().x0 + right.get_window_extent().x1) / 2
        title.set_x(sub.transSubfigure.inverted().transform((x, 0))[0])
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='sensitivity of STTC, L_V and H_S to perturbations of '
                    'the data, in AI and SI')
    parser.add_argument('--recompute', action='store_true',
                        help=f'compute the measures again, even if {CACHE} '
                             f'exists')
    args = parser.parse_args()
    if args.recompute or not os.path.exists(CACHE):
        np.savez(CACHE, **compute())
    values = dict(np.load(CACHE))
    report(values)
    save(plot(values), 'Fig_perturbations')
