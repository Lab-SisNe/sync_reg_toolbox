# Figure: the regimes of the Brunel network reconstructed from the NEST
# (g, eta) grid (network/grid_nest.py) with two measures:
#   irregularity  ISI CV of every neuron (measures/ISI_CV.py), averaged
#   synchrony     PLV of every neuron's spikes to the phase of the network
#                 rate (measures/PLV.py), in a band around the dominant
#                 frequency of the rate (measures/PSD.py), corrected for
#                 the chance level of neurons with few spikes (below)
#   A  mean firing rate   B  ISI CV   C  PLV
#   D  regimes, from thresholds on the three maps (classify), with the
#      boundaries of Brunel (2000), Fig. 2C, for comparison
#
# Chance correction: M random spike phases give PLV ~ sqrt(pi / 4M), so
# neurons with few spikes look locked. Each neuron's PLV_i^2 is replaced
# by the unbiased (M PLV_i^2 - 1) / (M - 1) (the pairwise phase
# consistency), averaged over neurons, and the square root of the average
# is the network PLV (0 without locking, at any rate).
#
# The measures of every run are computed once (a few minutes on 4
# processes) and stored in metrics.csv in the grid's folder; afterwards the
# script only redraws the figure (--recompute computes them again).
#
# Run from the repository root:
#   python figures/grid_regimes.py                            (D = 1.5 ms)
#   python figures/grid_regimes.py --grid data/grid_nest_D2   (D = 2 ms)
# Writes figures/Grid_regimes.pdf/.png (Grid_regimes_D2.pdf/.png, ...).

import argparse
import csv
import glob
import os
import sys
from multiprocessing import Pool

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from fig2_brunel_network import (AI_SI_FAST, AI_SI_SLOW, ETA_DOTTED, SR_AR,
                                 SR_DASHED, panel_labels, style)

GRID_DIR = 'data/grid_nest'
FIELDS = ['g', 'eta', 'rate', 'cv', 'f_peak', 'plv', 'plv_raw', 'chance']

T_START = 0.2              # s, transient left out
F_RANGE = (5, 3500)        # Hz, where the dominant frequency is looked for
                           # (its band, up to 3500*BAND, stays below the
                           # Nyquist frequency of 5 kHz)
BAND = np.sqrt(2)          # PLV band: f_peak / BAND .. f_peak * BAND
# Thresholds of classify. CV and PLV change continuously across the grid
# (a finite network has no sharp transitions), so the boundaries move
# with them:
#  - PLV_SYNC sits above the plateau of PLV = 0.25-0.35 of the weakly
#    oscillating asynchronous runs (g >= 4.8, eta <= 2.2); above it PLV
#    rises to 0.7 with the ~180 Hz rhythm of SI fast
#  - F_SLOW separates the eta = 1 row (rhythms of 30-50 Hz) from the rest
#    (above 50 Hz, mostly above 90 Hz)
RATE_Q = 0.1               # Hz, quiescent below this mean rate
CV_REGULAR = 0.3           # regular below this mean ISI CV
PLV_SYNC = 0.4             # synchronous above this PLV
F_SLOW = 60                # Hz, slow oscillation below this frequency

FONTSIZE = 8
plt.rcParams.update({'font.size': FONTSIZE, 'axes.labelsize': FONTSIZE,
                     'xtick.labelsize': FONTSIZE, 'ytick.labelsize': FONTSIZE})

REGIMES = ['Q', 'SR', 'AR', 'AI', 'SI_fast', 'SI_slow']
LABELS = {'Q': 'Q', 'SR': 'SR', 'AR': 'AR', 'AI': 'AI', 'SI_fast': 'SI fast',
          'SI_slow': 'SI slow'}
COLORS = {'Q': '0.88', 'SR': 'k', 'AR': '#FFC107', 'AI': 'C0',
          'SI_fast': 'C3', 'SI_slow': '#F2A7A3'}


def run_metrics(path):
    """Rate, mean ISI CV, dominant frequency and PLV of one stored run."""
    from brian2 import second
    from network.grid_nest import load_run
    from measures.ISI_CV import isi_cv_monitor
    from measures.PLV import network_spikes, plv, population_signal
    from measures.PSD import peak_frequency, psd

    result = load_run(path)
    spikes = network_spikes(result)
    N = result['NE'] + result['NI']
    y, dt = population_signal(result)
    t_end = len(y)*dt
    t = np.asarray(spikes.t/second)
    M = np.bincount(np.asarray(spikes.i)[t >= T_START], minlength=N)
    row = dict(g=result['g'], eta=result['eta'],
               rate=M.sum()/(N*(t_end - T_START)), cv=np.nan, f_peak=np.nan,
               plv=np.nan, plv_raw=np.nan, chance=np.nan)
    if row['rate'] < RATE_Q:
        return row

    row['cv'] = np.nanmean(isi_cv_monitor(spikes, N, T_START, t_end))
    f, S = psd(y[int(round(T_START/dt)):], dt, segment_length=0.4)
    f_peak = peak_frequency(f, S, *F_RANGE)
    row['f_peak'] = f_peak
    plv_i = plv(result, (f_peak/BAND, f_peak*BAND), T_START, t_end)
    ok = M >= 2
    ppc = (M[ok]*plv_i[ok]**2 - 1)/(M[ok] - 1)
    row['plv'] = np.sqrt(max(np.mean(ppc), 0))
    row['plv_raw'] = np.mean(plv_i[ok])
    row['chance'] = np.mean(np.sqrt(np.pi/(4*M[ok])))
    return row


def compute_metrics(grid_dir, processes=4):
    paths = sorted(glob.glob(os.path.join(grid_dir, 'g*_eta*.npz')))
    with Pool(processes) as pool:
        rows = []
        for n, row in enumerate(pool.imap_unordered(run_metrics, paths), 1):
            rows.append(row)
            print(f"[{n}/{len(paths)}] g = {row['g']:.1f}, eta = "
                  f"{row['eta']:.1f}: CV {row['cv']:.2f}, PLV {row['plv']:.2f}",
                  flush=True)
    rows.sort(key=lambda row: (row['g'], row['eta']))
    with open(os.path.join(grid_dir, 'metrics.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_metrics(grid_dir):
    with open(os.path.join(grid_dir, 'metrics.csv')) as f:
        rows = list(csv.DictReader(f))
    return {key: np.array([float(row[key]) for row in rows]) for key in FIELDS}


def classify(m):
    """Regime of every run: quiescent below RATE_Q; otherwise synchronous
    (PLV > PLV_SYNC) or asynchronous, regular (CV < CV_REGULAR) or
    irregular; synchronous irregular runs are slow below F_SLOW."""
    regime = np.empty(len(m['g']), dtype=object)
    for n in range(len(m['g'])):
        if m['rate'][n] < RATE_Q:
            regime[n] = 'Q'
            continue
        sync = m['plv'][n] > PLV_SYNC
        regular = m['cv'][n] < CV_REGULAR
        if regular:
            regime[n] = 'SR' if sync else 'AR'
        elif not sync:
            regime[n] = 'AI'
        else:
            regime[n] = 'SI_slow' if m['f_peak'][n] < F_SLOW else 'SI_fast'
    return regime


def as_grid(m, values):
    """values (one per run) as a 2D array, rows = eta, columns = g."""
    G, E = np.unique(m['g']), np.unique(m['eta'])
    grid = np.full((len(E), len(G)), np.nan)
    grid[np.searchsorted(E, m['eta']), np.searchsorted(G, m['g'])] = values
    return G, E, grid


def edges(centers):
    step = centers[1] - centers[0]
    return np.append(centers - step/2, centers[-1] + step/2)


def heatmap(ax, fig, m, values, cmap, label, norm=None, vmin=None,
            vmax=None):
    G, E, grid = as_grid(m, values)
    cmap = plt.get_cmap(cmap).copy()
    cmap.set_bad('0.88')                          # quiescent runs
    image = ax.pcolormesh(edges(G), edges(E), np.ma.masked_invalid(grid),
                          cmap=cmap, norm=norm, vmin=vmin, vmax=vmax)
    bar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.03)
    bar.set_label(label)
    bar.ax.tick_params(labelsize=FONTSIZE)
    bar.outline.set_visible(False)


def brunel_lines(ax):
    """Boundaries of Brunel (2000), Fig. 2C (D = 2 ms), as in Fig. 2."""
    for points in (SR_AR, AI_SI_SLOW, AI_SI_FAST):
        ax.plot(points[:, 0], points[:, 1], color='w', lw=2.2)
        ax.plot(points[:, 0], points[:, 1], color='k', lw=0.9)
    ax.plot(SR_DASHED[:, 0], SR_DASHED[:, 1], color='k', lw=0.8, ls='--')
    ax.axhline(ETA_DOTTED, color='k', lw=0.8, ls=':')


def regime_map(ax, m, regime):
    codes = np.array([REGIMES.index(r) for r in regime], dtype=float)
    G, E, grid = as_grid(m, codes)
    cmap = ListedColormap([COLORS[r] for r in REGIMES])
    ax.pcolormesh(edges(G), edges(E), grid, cmap=cmap, vmin=-0.5,
                  vmax=len(REGIMES) - 0.5)
    brunel_lines(ax)
    # each regime named at the center of its cells (identity not by color
    # alone)
    outline = [patheffects.withStroke(linewidth=2.2, foreground='w')]
    for r in REGIMES:
        cells = regime == r
        if cells.sum() < 3:
            continue
        g0, e0 = np.median(m['g'][cells]), np.median(m['eta'][cells])
        if r == 'SI_slow':
            # a thin strip: labelled from below, as in Fig. 2
            ax.annotate(LABELS[r], xy=(g0, e0), xytext=(6.6, 0.45),
                        ha='center', va='center', fontsize=FONTSIZE,
                        fontweight='bold', path_effects=outline,
                        arrowprops=dict(arrowstyle='-', color='k', lw=0.8,
                                        shrinkA=0, shrinkB=0))
            continue
        ax.text(g0, e0, LABELS[r], ha='center', va='center',
                fontsize=FONTSIZE, fontweight='bold', path_effects=outline,
                color='k')
    present = [r for r in REGIMES if np.any(regime == r)]
    ax.legend(handles=[Patch(color=COLORS[r], label=LABELS[r])
                       for r in present],
              fontsize=FONTSIZE, frameon=False, loc='upper left',
              bbox_to_anchor=(1.02, 1.0), handlelength=1.2)


def grid_delay(grid_dir):
    """Synaptic delay D (ms) of the runs of a grid."""
    path = glob.glob(os.path.join(grid_dir, 'g*_eta*.npz'))[0]
    with np.load(path) as f:
        return float(f['D_ms'])


def plot(m, D):
    regime = classify(m)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))
    ax_rate, ax_cv, ax_plv, ax_reg = axes.ravel()
    rate = np.where(m['rate'] < RATE_Q, np.nan, m['rate'])
    heatmap(ax_rate, fig, m, rate, 'Greys', 'mean rate (Hz)',
            norm=LogNorm(1, 400))
    heatmap(ax_cv, fig, m, m['cv'], 'Blues', 'mean ISI CV', vmin=0, vmax=1)
    heatmap(ax_plv, fig, m, m['plv'], 'Purples', 'PLV (chance corrected)',
            vmin=0, vmax=1)
    regime_map(ax_reg, m, regime)
    ax_rate.set_title('firing rate', fontsize=FONTSIZE)
    ax_cv.set_title('irregularity', fontsize=FONTSIZE)
    ax_plv.set_title('synchrony', fontsize=FONTSIZE)
    ax_reg.set_title(f'regimes, $D$ = {D:g} ms\n'
                     '(lines: Brunel 2000, $D$ = 2 ms)', fontsize=FONTSIZE)
    for ax in axes.ravel():
        ax.set_xlim(0.2, 8.2)
        ax.set_ylim(0.1, 4.1)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_xlabel(r'relative inhibition $g$')
        ax.set_ylabel(r'external drive $\eta$')
        ax.set_aspect('auto')
        style(ax)
    fig.tight_layout(h_pad=1.5, w_pad=1.5)
    fig.canvas.draw()
    panel_labels(fig, [(ax_rate, 'A'), (ax_cv, 'B')])
    panel_labels(fig, [(ax_plv, 'C'), (ax_reg, 'D')])
    return fig, regime


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Regimes of the NEST (g, eta) grid from ISI CV and PLV')
    parser.add_argument('--recompute', action='store_true',
                        help='compute the measures again')
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--grid', default=GRID_DIR,
                        help=f'folder of the grid, default {GRID_DIR}')
    args = parser.parse_args()
    if args.recompute or not os.path.exists(os.path.join(args.grid,
                                                         'metrics.csv')):
        compute_metrics(args.grid, args.processes)
    fig, regime = plot(read_metrics(args.grid), grid_delay(args.grid))
    for r in REGIMES:
        print(f"{LABELS[r]:8s} {np.sum(regime == r):3d} runs")
    for ext in ('pdf', 'png'):
        suffix = os.path.basename(os.path.normpath(args.grid)).replace(
            'grid_nest', '')                    # '' or e.g. '_D2'
        path = os.path.join(HERE, f'Grid_regimes{suffix}.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print('saved', path)
