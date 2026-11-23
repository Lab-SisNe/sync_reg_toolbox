# Figure: dependence of the mean pairwise STTC on the number of pairs it is
# averaged over, in the AI and SI anchor regimes of the Brunel network
# (REGIMES of network/run_brunel.py, D = 2 ms).
#
# All inhibitory neurons are recorded. For each seed, N_PAIRS[-1] random
# pairs of distinct neurons are drawn and the mean STTC of the first n of
# them is taken for every n in N_PAIRS (the pair sets are nested). Values
# are relative to the mean STTC of N_PAIRS[-1] pairs drawn with a separate
# fixed seed, PAIR_SEED. Markers are the mean over N_SEEDS seeds, whiskers
# +-1 s.d.
#
# The network is simulated once per regime, as in fig_perturbations_I.py
# (same parameters, analysis window and STTC tolerance). Same figure as
# fig_sttc_pairs_E.py, which analyses the excitatory neurons.
#
# Run from the repository root:
#   python figures/fig_sttc_pairs_I.py
# Writes figures/output/Fig_sttc_pairs_I.pdf and .png.

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import second
from matplotlib.ticker import FuncFormatter, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'output')      # the figures (PDF and PNG)
sys.path.insert(0, os.path.dirname(HERE))

from network.run_brunel import run_brunel, REGIMES
from measures.STTC import sttc_pair

FONTSIZE = 8
LABELSIZE = 10             # axis labels
TITLESIZE = 10             # panel title
plt.rcParams.update({'font.size': FONTSIZE, 'axes.labelsize': LABELSIZE,
                     'xtick.labelsize': FONTSIZE, 'ytick.labelsize': FONTSIZE})

T_START = 0.2              # s, initial transient left out of the analysis
T_END = 2.2                # s, end of the simulation
DELTA = 0.5                # s, STTC coincidence tolerance
N_PAIRS = np.array([10, 50, 100, 500, 1000, 5000])
N_SEEDS = 10               # repetitions, with seeds 1 .. N_SEEDS
PAIR_SEED = 0              # seed of the reference pairs

# regime: label and color (the STTC colors of fig_perturbations_I.py)
REGIME_STYLE = {'AI': dict(label='AI', color='#000000'),
                'SI': dict(label='SI', color='#D55E00')}


def style(ax):
    for spine in ('right', 'top'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE)


def simulate(name):
    """Spikes (neuron index, time in s) of the inhibitory neurons in one
    regime, within the analysis window [T_START, T_END), and the
    simulation step dt (s), the grid the spike times lie on."""
    result = run_brunel(**REGIMES[name], simtime=T_END * second)
    spikes = result['spI']
    i, t = np.asarray(spikes.i), np.asarray(spikes.t / second)
    keep = t >= T_START
    return dict(i=i[keep], t=t[keep], N=result['NI'],
                dt=float(spikes.clock.dt / second))


def spike_trains(sim):
    """Sorted spike times of each of the N neurons."""
    i, t, N = sim['i'], sim['t'], sim['N']
    order = np.lexsort((t, i))            # sort by neuron, then time
    i, t = i[order], t[order]
    first = np.searchsorted(i, np.arange(N + 1))
    return [t[first[a]:first[a + 1]] for a in range(N)]


def pair_sttc(trains, dt, rng):
    """STTC of N_PAIRS[-1] random pairs of distinct neurons, NaN for the
    pairs with a silent neuron. The spike times lie on the simulation grid
    of step dt, so coincidences are counted in whole steps."""
    n = len(trains)
    a = rng.integers(n, size=N_PAIRS[-1])
    b = (a + rng.integers(1, n, size=N_PAIRS[-1])) % n      # b != a
    return np.array([sttc_pair(trains[x], trains[y], DELTA, T_START, T_END,
                               dt=dt)
                     if len(trains[x]) and len(trains[y]) else np.nan
                     for x, y in zip(a, b)])


def run(sims):
    """Mean STTC of the first n pairs for every n in N_PAIRS, relative to
    the reference, {regime: array (seed, n)}."""
    data = {}
    for name, sim in sims.items():
        trains = spike_trains(sim)
        reference = np.nanmean(pair_sttc(trains, sim['dt'],
                                         np.random.default_rng(PAIR_SEED)))
        rows = []
        for seed in range(1, N_SEEDS + 1):
            values = pair_sttc(trains, sim['dt'], np.random.default_rng(seed))
            rows.append([np.nanmean(values[:n]) for n in N_PAIRS])
        data[name] = np.array(rows) / reference
        print(name, 'done')
    return data


def plot(data):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for name, rs in REGIME_STYLE.items():
        mean = np.nanmean(data[name], axis=0)
        sd = np.nanstd(data[name], axis=0)
        ax.errorbar(N_PAIRS, mean, yerr=sd, color=rs['color'], marker='o',
                    markersize=3, lw=1, elinewidth=0.6, capsize=2,
                    label=rs['label'])
    ax.axhline(1, color='0.6', lw=0.6, zorder=0)
    ax.set_xscale('log')
    ax.set_xticks([10, 100, 1000, 10000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_title('Number of STTC pairs', fontsize=TITLESIZE,
                 fontweight='bold')
    ax.set_xlabel('$N_{pairs}$')
    ax.set_ylabel('Relative value')
    ax.legend(frameon=False, fontsize=FONTSIZE)
    style(ax)
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    data = run({name: simulate(name) for name in REGIME_STYLE})
    fig = plot(data)
    for ext in ('pdf', 'png'):
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, f'Fig_sttc_pairs_I.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print('saved', path)
