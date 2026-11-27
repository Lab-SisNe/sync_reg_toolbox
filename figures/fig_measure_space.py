# Figure: the runs of the (g, eta) grid (network/grid.py) in a measure
# space of synchrony and regularity: mean STTC (horizontal) against the
# mean ISI CV of the neurons (vertical, log axis; --regularity cv2: the
# mean CV2 instead). A all active runs; B zoom on the AI and SI runs (ZOOM;
# dotted box of A), crowded at a mean STTC near 0. Every active run is
# one marker:
#   AI  asynchronous irregular   circles
#   AR  asynchronous regular     triangles
#   SI  synchronous irregular    squares
#   SR  synchronous regular      diamonds
#   *   transitional: within EDGE grid steps of a run of another regime,
#       faded (STAR_ALPHA; 0 leaves them out)
# with the regime of its point of the (g, eta) plane, from the borders of
# figures/grid_gradient.py (no thresholds on these measures). The color is
# the oscillatory power of the network rate (below). The dashed outlines
# surround the runs of each regime that are not transitional (their
# convex hull, widened by PAD); they are drawn by hand from the runs, not
# fitted confidence regions or phase boundaries. Quiescent runs (mean rate
# below grid_regimes.RATE_Q) have no ISIs and are left out.
#
# Measures of every run, after the transient T_START:
#   mean STTC   over N_PAIRS random pairs of excitatory neurons
#               (measures/STTC.py), tolerance DELTA_T. The regular regimes
#               oscillate at 475 Hz (SR) to 950 Hz (AR), periods of 1 to
#               2 ms, shorter than DELTA_T: their tiles cover most of the
#               recording, so their STTC depends on DELTA_T (Fig5B).
#   CV_ISI      the mean ISI CV of metrics.csv (grid_regimes.py)
#   CV2         the mean CV2 of metrics.csv, with --regularity cv2
#               (measures/CV2.py): ~0 for clock-like firing, ~1 for
#               Poisson, insensitive to slow changes of the rate
#   power       fraction of the power of the network rate between F_MIN
#               and the Nyquist frequency that lies in the band
#               f_peak / BAND .. f_peak * BAND around its dominant frequency
#               (measures/PSD.py, Welch, 0.4 s segments, as grid_regimes.py):
#               small for a flat spectrum, 1 when one rhythm holds all the
#               power.
# They are computed once (a few minutes on 4 processes) and stored in
# measure_space.csv in the grid's folder.
#
# Run from the repository root:
#   python figures/fig_measure_space.py                       (D = 2 ms)
#   python figures/fig_measure_space.py --grid data/grid_D1.5 (D = 1.5 ms)
# Writes figures/output/Fig_measure_space.pdf and .png (with the suffix
# _D1.5 for the other grid, _cv2 for --regularity cv2); --recompute measures
# the runs again.

import argparse
import csv
import glob
import os
from multiprocessing import Pool

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'output')      # the figures (PDF and PNG)

import grid_gradient as gg
import grid_regimes as gr

GRID_DIR = 'data/grid_D2'
T_START = gr.T_START       # s, transient left out
DELTA_T = 5e-3             # s, STTC tolerance
N_PAIRS = 300              # random pairs of excitatory neurons per run
SEED = 42                  # seed of the pairs
F_MIN = 5                  # Hz, lowest frequency of the power fraction
EDGE = 1.0                 # grid steps: closer to another regime is
                           # transitional
STAR_ALPHA = 0.2           # opacity of the transitional runs (0: hidden)
PAD = 0.03                 # widening of the outlines (axes fraction)
FIELDS = ['g', 'eta', 'sttc', 'power']
REGULARITY = {'cv2': r'$\mathrm{CV}_2$',
              'cv': r'$\mathrm{CV}_{\mathrm{ISI}}$'}
ZOOM = ['AI', 'SI']        # regimes of the zoom panel B
MARKERS = {'AI': 'o', 'AR': '^', 'SI': 's', 'SR': 'D'}
CMAP = 'viridis'

FONTSIZE = 8
plt.rcParams.update({'font.size': FONTSIZE, 'axes.labelsize': FONTSIZE,
                     'xtick.labelsize': FONTSIZE, 'ytick.labelsize': FONTSIZE})


# --- measures of every run ------------------------------------------------

def run_measures(path):
    """Mean STTC and oscillatory power of one stored run."""
    from network.grid import load_run
    from measures.PSD import peak_frequency, psd
    from measures.STTC import sttc_pairs

    r = load_run(path)
    row = dict(g=r['g'], eta=r['eta'], sttc=np.nan, power=np.nan)
    dt, t_end = r['dt'], r['t_end']
    y = np.asarray(r['rate'])[int(round(T_START/dt)):]
    if not np.any(y):
        return row                                   # quiescent
    values = sttc_pairs(r['trains_E'], DELTA_T, T_START, t_end,
                        n_pairs=N_PAIRS, seed=SEED, dt=dt)
    if np.any(np.isfinite(values)):
        row['sttc'] = np.nanmean(values)
    f, S = psd(y, dt, segment_length=0.4)
    f_peak = peak_frequency(f, S, *gr.F_RANGE)
    if np.isfinite(f_peak):
        total = S[f >= F_MIN].sum()
        band = S[(f >= f_peak/gr.BAND) & (f <= f_peak*gr.BAND)].sum()
        row['power'] = band/total
    return row


def measures_path(grid_dir):
    return os.path.join(grid_dir, 'measure_space.csv')


def compute_measures(grid_dir, processes=4):
    paths = sorted(glob.glob(os.path.join(grid_dir, 'g*_eta*.npz')))
    rows = []
    with Pool(processes) as pool:
        for n, row in enumerate(pool.imap_unordered(run_measures, paths), 1):
            rows.append(row)
            print(f"[{n}/{len(paths)}] g = {row['g']:.1f}, eta = "
                  f"{row['eta']:.1f}: STTC {row['sttc']:.3f}, "
                  f"power {row['power']:.2f}", flush=True)
    rows.sort(key=lambda row: (row['g'], row['eta']))
    with open(measures_path(grid_dir), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_measures(grid_dir):
    with open(measures_path(grid_dir)) as f:
        rows = list(csv.DictReader(f))
    return {key: np.array([float(row[key]) for row in rows])
            for key in FIELDS}


# --- regimes --------------------------------------------------------------

def regimes(m):
    """Regime of every run (grid_gradient), and whether it is transitional:
    within EDGE grid steps of a point of another active regime."""
    codes = gg.analyse(m, gg.SIGMA)['codes']
    r, c = gg.pixels(np.column_stack([m['g'], m['eta']]))
    r, c = np.rint(r).astype(int), np.rint(c).astype(int)
    own = codes[r, c]
    q = gg.REGIME_NAMES.index('Q')
    near = np.zeros(len(own), bool)
    for k in range(len(gg.REGIME_NAMES)):
        if k == q:
            continue
        other = (codes != k) & (codes != q)
        if not other.any():
            continue
        depth = distance_transform_edt(~other)[r, c]/gg.grid_step(m)
        near |= (own == k) & (depth < EDGE)
    return np.array(gg.REGIME_NAMES)[own], near


# --- figure ---------------------------------------------------------------

def outline(ax, x, y):
    """Dashed convex hull of the points, widened by PAD of the axes (in
    axes coordinates, so it follows the log axis), with rounded corners."""
    to_ax = ax.transData + ax.transAxes.inverted()
    pts = to_ax.transform(np.column_stack([x, y]))
    t = np.linspace(0, 2*np.pi, 24, endpoint=False)
    ring = (pts[:, None, :] + PAD*np.stack([np.cos(t), np.sin(t)], -1)
            ).reshape(-1, 2)
    ring = ring[ConvexHull(ring).vertices]
    ring = np.vstack([ring, ring[:1]])
    ax.plot(*ring.T, ls='--', lw=0.8, color='0.35', zorder=1,
            transform=ax.transAxes)


def draw(ax, x, y, p, names, near, active, kw, ylabel, outlines=True):
    """Runs of every regime (markers) and, faded by STAR_ALPHA, the
    transitional runs (stars)."""
    ax.set_yscale('log')
    for name, marker in MARKERS.items():
        core = active & (names == name) & ~near
        if not core.any():
            continue
        if outlines:
            outline(ax, x[core], y[core])
        ax.scatter(x[core], y[core], c=p[core], marker=marker, s=14,
                   label=name, **kw)
    edge = active & near
    if STAR_ALPHA > 0:
        ax.scatter(x[edge], y[edge], c=p[edge], marker='*', s=36,
                   **{**kw, 'alpha': STAR_ALPHA, 'zorder': 2})
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
    ax.set_xlabel(f'mean STTC ($\\Delta t$ = {DELTA_T*1e3:g} ms)')
    ax.set_ylabel(ylabel)
    gg.style(ax)


def plot(m, s, names, near, key='cv'):
    """A all active runs; B zoom on the runs of the regimes ZOOM that are
    not transitional (the dotted box of A)."""
    active = ((m['rate'] >= gr.RATE_Q) & np.isfinite(m[key])
              & np.isfinite(s['sttc']) & np.isin(names, list(MARKERS)))
    x, y, p = s['sttc'], m[key], s['power']
    norm = plt.Normalize(0, np.nanmax(p[active]))
    kw = dict(cmap=CMAP, norm=norm, edgecolors='k', linewidths=0.3,
              zorder=3)
    fig, (ax, ax_b) = plt.subplots(1, 2, figsize=(7.0, 3.0),
                                   gridspec_kw=dict(wspace=0.3))

    for a in (ax, ax_b):
        a.set_yscale('log')
    lo, hi = np.min(x[active]), np.max(x[active])
    ax.set_xlim(lo - 0.06*(hi - lo), hi + 0.06*(hi - lo))
    ax.set_ylim(np.min(y[active])/1.5, np.max(y[active])*1.6)
    sub = active & np.isin(names, ZOOM) & ~near
    span = np.ptp(x[sub])
    box_x = (x[sub].min() - 0.15*span, x[sub].max() + 0.15*span)
    box_y = (y[sub].min()/1.15, y[sub].max()*1.15)
    ax_b.set_xlim(*box_x)
    ax_b.set_ylim(*box_y)
    draw(ax, x, y, p, names, near, active, kw, REGULARITY[key])
    draw(ax_b, x, y, p, names, near, active, kw, REGULARITY[key])
    ax_b.yaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
    ax.add_patch(plt.Rectangle((box_x[0], box_y[0]), box_x[1] - box_x[0],
                               box_y[1] - box_y[0], fill=False, ls=':',
                               lw=0.8, color='k', zorder=4))

    kinds = [('AI', 'o', 4, 1), ('AR', '^', 4, 1), ('SI', 's', 4, 1),
             ('SR', 'D', 3.5, 1)]
    if STAR_ALPHA > 0:
        kinds.append(('transitional', '*', 6.5, STAR_ALPHA))
    handles = [plt.Line2D([], [], ls='', marker=mk, mfc='0.8', mec='k',
                          mew=0.4, ms=ms, alpha=alpha, label=lb)
               for lb, mk, ms, alpha in kinds]
    ax.legend(handles=handles, loc='lower left', frameon=False,
              fontsize=FONTSIZE, handletextpad=0.2, borderaxespad=0.2)
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP),
                        ax=[ax, ax_b], pad=0.02, fraction=0.03)
    cbar.set_label('oscillatory power (a.u.)')
    cbar.ax.tick_params(labelsize=FONTSIZE)
    cbar.outline.set_linewidth(0.5)
    gg.panel_labels(fig, [(ax, 'A'), (ax_b, 'B')])

    print(f"{active.sum()} active runs, {np.sum(active & near)} "
          "transitional")
    for n in MARKERS:
        core = active & (names == n) & ~near
        if core.any():
            print(f"  {n} {core.sum()}: STTC {x[core].min():.3f} .. "
                  f"{x[core].max():.3f}, {key} {y[core].min():.4f} .. "
                  f"{y[core].max():.2f}, median power "
                  f"{np.nanmedian(p[core]):.2f}")
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Runs of a (g, eta) grid in the space of mean STTC '
                    'and CV2 or ISI CV')
    parser.add_argument('--grid', default=GRID_DIR,
                        help=f'folder of the grid, default {GRID_DIR}')
    parser.add_argument('--recompute', action='store_true',
                        help='measure the runs again')
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--regularity', choices=list(REGULARITY),
                        default='cv', help='vertical axis, default cv')
    args = parser.parse_args()
    if args.recompute or not os.path.exists(measures_path(args.grid)):
        compute_measures(args.grid, args.processes)
    m = gr.read_metrics(args.grid)
    s = read_measures(args.grid)
    if not (np.array_equal(m['g'], s['g'])
            and np.array_equal(m['eta'], s['eta'])):
        raise ValueError('metrics.csv and measure_space.csv list other runs')
    fig = plot(m, s, *regimes(m), key=args.regularity)
    delay = gr.grid_delay(args.grid)
    suffix = ('' if delay == 2 else f'_D{delay:g}') + (
        '' if args.regularity == 'cv' else f'_{args.regularity}')
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ('pdf', 'png'):
        path = os.path.join(OUT_DIR, f'Fig_measure_space{suffix}.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print('wrote', path)
