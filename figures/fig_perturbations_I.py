# Figure: sensitivity of three measures to controlled perturbations of the
# recorded data, in the AI and SI anchor regimes of the Brunel network
# (REGIMES of network/run_brunel_v2.py, D = 2 ms):
#   mean pairwise STTC, median L_V and normalized spectral entropy H_S of
#   the population rate, each relative to its value on the unperturbed data
#   A  random deletion of a fraction p of the spikes
#   B  independent Gaussian jitter of every spike time (s.d. sigma_jitter)
#   C  random subsampling of N_obs recorded neurons
#   D  duration T of the observation window
#
# The network is simulated once per regime (network/run_brunel_v2.py,
# with Bernoulli connectivity, as in network/run_brunel.py) and only the
# spikes of its inhibitory neurons are analysed; only the recorded data or
# the analysis are modified. Each perturbation is repeated with N_SEEDS
# seeds of the perturbation (which spikes are deleted, the jitter, the
# neurons sampled): points are the mean over seeds, whiskers +-1 s.d.
# (none in D, where the window always starts at T_START). The STTC pairs
# are drawn with a fixed seed, PAIR_SEED. Same figure as
# fig_perturbations_E.py, which analyses the excitatory neurons.
#
# Run from the repository root:
#   python figures/fig_perturbations_I.py
# Writes figures/output/Fig_perturbations_I.pdf and .png.

import os
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import second
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'output')      # the figures (PDF and PNG)
sys.path.insert(0, os.path.dirname(HERE))

from network.run_brunel_v2 import run_brunel, REGIMES
from measures.LV import lv_monitor
from measures.PSD import psd
from measures.STTC import sttc_pair
from measures.pop_rate import binned_rate_monitor
from measures.spectral_entropy import spectral_entropy

FONTSIZE = 8
LABELSIZE = 10             # axis labels
TITLESIZE = 10             # panel titles
plt.rcParams.update({'font.size': FONTSIZE, 'axes.labelsize': LABELSIZE,
                     'xtick.labelsize': FONTSIZE, 'ytick.labelsize': FONTSIZE})

DT = 1e-4                  # s, time step of the simulation and rate bins
T_START = 0.2              # s, initial transient left out of the analysis
T_END = 2.2                # s, end of the simulation
DELTA = 0.5               # s, STTC coincidence tolerance
N_PAIRS = 500              # random pairs in the mean STTC (500 for the
                           # final figure)
SEGMENT = 0.1              # s, Welch segment of the PSD (10 Hz resolution),
                           # short enough for the shortest window in D
F_RANGE = (10, 500)        # Hz, frequency range of H_S
N_SEEDS = 10                # repetitions of each perturbation (10 for the
                           # final figure)
PAIR_SEED = 0              # seed of the STTC pairs, fixed across the seeds
                           # of the perturbations

# regime: label and one color per measure (cool for AI, warm for SI)
REGIME_STYLE = {'AI': dict(label='AI', colors=dict(sttc='#000000',
                                                   lv='#0072B2',
                                                   hs='#56B4E9')),
                'SI': dict(label='SI', colors=dict(sttc='#D55E00',
                                                   lv='#E69F00',
                                                   hs='#CC79A7'))}
# measure: label, line style and marker
MEASURES = {'sttc': dict(label='STTC', ls='-', marker='o'),
            'lv': dict(label='$L_V$', ls='--', marker='s'),
            'hs': dict(label='$H_S$', ls=':', marker='^')}

P_DELETE = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
SIGMA_JITTER = np.array([0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]) * 1e-3   # s
N_OBS = np.array([10, 30, 100, 300, 1000, 2500])         # up to all NI
T_OBS = np.arange(0.25, T_END - T_START + 1e-9, 0.25)                  # s
YLIM = {'A': (0.5, 2.5), 'B': (0.5, 5.0),     # relative value, per panel
        'C': (0.5, 2.0), 'D': (0.5, 2.0)}


def style(ax):
    for spine in ('right', 'top'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE)


def panel_labels(fig, axes, pad=0.01):
    """Letters A, B, ... at the top left of each panel (including its tick
    and axis labels)."""
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    for letter, ax in zip('ABCD', axes):
        box = to_fig.transform(ax.get_tightbbox(renderer))
        fig.text(box[0, 0] - pad, box[1, 1], letter, fontsize=10,
                 fontweight='bold', va='top', ha='right')


def simulate(name):
    """Spikes (neuron index, time in s) of the inhibitory neurons in one
    regime, within the analysis window [T_START, T_END); indices are
    0 .. NI-1."""
    result = run_brunel(**REGIMES[name], simtime=T_END * second,
                        connectivity='bernoulli')
    spikes = result['spI']
    i, t = np.asarray(spikes.i), np.asarray(spikes.t / second)
    keep = t >= T_START
    return dict(i=i[keep], t=t[keep], N=result['NI'])


def random_pairs(neurons):
    """All pairs of the neurons if there are at most N_PAIRS of them,
    otherwise N_PAIRS random pairs of distinct neurons, drawn with the fixed
    PAIR_SEED (the same pairs for every seed of the perturbations)."""
    n = len(neurons)
    if n * (n - 1) // 2 <= N_PAIRS:
        a, b = np.triu_indices(n, k=1)
    else:
        rng = np.random.default_rng(PAIR_SEED)
        a = rng.integers(n, size=N_PAIRS)
        b = (a + rng.integers(1, n, size=N_PAIRS)) % n      # b != a
    return np.column_stack([neurons[a], neurons[b]])


def measures(i, t, N, neurons, pairs, t0, t1):
    """Mean STTC of the pairs, median L_V of the neurons and H_S of the
    population rate of the neurons, from the spikes (i, t) in [t0, t1) of
    a network of N neurons."""
    keep = (t >= t0) & (t < t1)
    i, t = i[keep], t[keep]
    order = np.lexsort((t, i))            # sort by neuron, then time
    i, t = i[order], t[order]

    # spike train of neuron k: t[first[k]:first[k + 1]]; pairs with a
    # silent neuron are left out
    first = np.searchsorted(i, np.arange(N + 1)) 
    trains = [t[first[a]:first[a + 1]] for a in range(N)] #first[k] is the position where neuron k's spikes begin
    values = [sttc_pair(trains[a], trains[b], DELTA, t0, t1)
              for a, b in pairs if len(trains[a]) and len(trains[b])]
    sttc_mean = np.mean(values) if values else np.nan

    spikes = SimpleNamespace(i=i, t=t * second)
    lv_median = np.nanmedian(lv_monitor(spikes, N, t0, t1)[neurons])

    # the rate of a 100 ms window can have one bin less than SEGMENT
    # because of float rounding
    _, r = binned_rate_monitor(spikes, len(neurons), DT, t0, t1)
    f, S = psd(r, DT, min(SEGMENT, len(r) * DT))
    hs = spectral_entropy(f, S, *F_RANGE)
    return np.array([sttc_mean, lv_median, hs])


def perturbations(sim, seed):
    """Measures (one row per x value, columns as in MEASURES) of the four
    perturbations with one seed, relative to the unperturbed data."""
    rng = np.random.default_rng(seed)
    i, t, N = sim['i'], sim['t'], sim['N']
    everyone = np.arange(N)
    pairs = random_pairs(everyone)
    reference = measures(i, t, N, everyone, pairs, T_START, T_END)
    out = {}

    # A: delete each spike independently with probability p
    out['A'] = [measures(i[keep], t[keep], N, everyone, pairs, T_START,
                         T_END)
                for p in P_DELETE
                for keep in [rng.random(len(t)) >= p]]

    # B: Gaussian jitter; spikes jittered out of the window are dropped
    # (measures sorts the spike times of each neuron again)
    out['B'] = [measures(i, t + rng.normal(0, sigma, len(t)), N, everyone,
                         pairs, T_START, T_END)
                for sigma in SIGMA_JITTER]

    # C: N_obs random neurons; STTC on pairs of observed neurons only
    out['C'] = []
    for n_obs in N_OBS:
        neurons = np.sort(rng.choice(N, n_obs, replace=False))
        keep = np.isin(i, neurons)
        out['C'].append(measures(i[keep], t[keep], N, neurons,
                                 random_pairs(neurons), T_START, T_END))

    # D: window of duration T starting right after the transient
    out['D'] = [measures(i, t, N, everyone, pairs, T_START, T_START + T)
                for T in T_OBS]

    return {key: np.array(rows) / reference for key, rows in out.items()}


def run(sims):
    """Relative measures, {regime: {panel: array (seed, x, measure)}}."""
    data = {}
    for name, sim in sims.items():
        runs = [perturbations(sim, seed) for seed in range(N_SEEDS)]
        data[name] = {key: np.array([r[key] for r in runs])
                      for key in 'ABCD'}
        print(name, 'done')
    return data


def plot(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2))
    axes = axes.ravel()
    # title, x values, x label, x scale and x ticks (None: automatic); four
    # ticks in B, C and D
    panels = [('Random spike deletion', P_DELETE,
               '$p$', 'linear', None),
              ('Temporal jitter', SIGMA_JITTER * 1e3,
               r'$\sigma_{jitter}$ (ms)', 'log', [0.1, 0.5, 2, 10]),
              ('Neuronal subsampling', N_OBS,
               r'$N_{obs}$', 'log', [10, 100, 1000, 2500]),
              ('Observation window duration', T_OBS * 1e3,
               '$T$ (ms)', 'linear', [500, 1000, 1500, 2000])]
    for ax, key, (title, x, xlabel, xscale, xticks) in zip(axes, 'ABCD',
                                                           panels):
        for name, rs in REGIME_STYLE.items():
            values = data[name][key]
            mean = np.nanmean(values, axis=0)
            sd = np.nanstd(values, axis=0)
            for k, (measure, ms) in enumerate(MEASURES.items()):
                # no whiskers in D, where every seed gives the same values
                ax.errorbar(x, mean[:, k],
                            yerr=None if key == 'D' else sd[:, k],
                            color=rs['colors'][measure], ls=ms['ls'],
                            marker=ms['marker'], markersize=3, lw=1,
                            elinewidth=0.6, capsize=2,
                            label=f"{rs['label']} – {ms['label']}")
        ax.axhline(1, color='0.6', lw=0.6, zorder=0)
        ax.set_xscale(xscale)
        if xticks is not None:
            ax.set_xticks(xticks)
        ax.set_ylim(*YLIM[key])
        ax.yaxis.set_major_locator(MultipleLocator(1.0 if key == 'B' else 0.5))
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() == 'log':
                axis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
                axis.set_minor_locator(NullLocator())
        ax.set_title(title, fontsize=TITLESIZE, fontweight='bold')
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Relative value')
        style(ax)

    # one column per measure, one row per regime (the legend fills columns
    # first)
    handles, labels = axes[0].get_legend_handles_labels()
    n = len(MEASURES)
    order = [r * n + k for k in range(n) for r in range(len(REGIME_STYLE))]
    handles = [handles[j] for j in order]
    labels = [labels[j] for j in order]
    fig.legend(handles, labels, ncol=n, loc='upper center',
               bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=FONTSIZE)
    fig.tight_layout(h_pad=1.5, w_pad=1.5)
    fig.canvas.draw()
    panel_labels(fig, axes)
    return fig


if __name__ == '__main__':
    data = run({name: simulate(name) for name in REGIME_STYLE})
    fig = plot(data)
    for ext in ('pdf', 'png'):
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, f'Fig_perturbations_I.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print('saved', path)
