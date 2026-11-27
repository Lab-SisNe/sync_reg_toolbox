# Figure: the runs of a (g, eta) grid (network/grid.py) in a measure space
# of synchrony and regularity: mean STTC (horizontal) against the mean ISI
# CV of the neurons (vertical, log axis; --regularity cv2: the mean CV2
# instead). A all active runs; B zoom on the AI and SI runs (ZOOM; dotted
# box of A), crowded at a mean STTC near 0. Every active run is one marker:
#   AI  asynchronous irregular   circles
#   AR  asynchronous regular     triangles
#   SI  synchronous irregular    squares
#   SR  synchronous regular      diamonds
#   *   transitional: within EDGE grid steps of a run of another regime,
#       faded (STAR_ALPHA; 0 leaves them out)
# with the regime of its point of the (g, eta) plane, from the borders of
# fig_grid_regimes.py (no thresholds on these measures). The color is the
# oscillatory power of the network rate. The dashed outlines surround the
# runs of each regime that are not transitional (their convex hull,
# widened by PAD); they are drawn from the runs, not fitted confidence
# regions or phase boundaries. Quiescent runs have no ISIs and are left
# out.
#
# The measures of every run are those of grid_metrics.py: the mean STTC of
# pairs of excitatory neurons (window STTC_DELTA), the mean CV_ISI or CV2,
# and the oscillatory power, the fraction of the power of the network rate
# that lies in the band around its dominant frequency. The regular regimes
# oscillate with periods shorter than STTC_DELTA: their tiles cover most of
# the recording, so their STTC depends on STTC_DELTA (fig_correlations.py).
#
# Run from the repository root:
#   python figures/fig_measure_space.py                   (GRID_DIR, D = 2 ms)
#   python figures/fig_measure_space.py --grid data/grid  (D = 1.5 ms)
# Writes figures/output/Fig_measure_space.svg and .pdf (with a suffix for
# another grid, and _cv2 for --regularity cv2).

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull

import fig_grid_regimes as gg
import grid_metrics as gr
from settings import STTC_DELTA, panel_labels, save, style

EDGE = 1.0                 # grid steps: closer to another regime is
                           # transitional
STAR_ALPHA = 0.2           # opacity of the transitional runs (0: hidden)
PAD = 0.03                 # widening of the outlines (axes fraction)
REGULARITY = {'cv2': r'$\mathrm{CV}_2$',
              'cv': r'$\mathrm{CV}_{\mathrm{ISI}}$'}
ZOOM = ['AI', 'SI']        # regimes of the zoom panel B
MARKERS = {'AI': 'o', 'AR': '^', 'SI': 's', 'SR': 'D'}
CMAP = 'viridis'


def regimes(m):
    """Regime of every run (fig_grid_regimes), and whether it is
    transitional: within EDGE grid steps of a point of another active
    regime."""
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
        depth = distance_transform_edt(~other)[r, c] / gg.grid_step(m)
        near |= (own == k) & (depth < EDGE)
    return np.array(gg.REGIME_NAMES)[own], near


def outline(ax, x, y):
    """Dashed convex hull of the points, widened by PAD of the axes (in
    axes coordinates, so it follows the log axis), with rounded corners."""
    to_ax = ax.transData + ax.transAxes.inverted()
    pts = to_ax.transform(np.column_stack([x, y]))
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = (pts[:, None, :] + PAD * np.stack([np.cos(t), np.sin(t)], -1)
            ).reshape(-1, 2)
    ring = ring[ConvexHull(ring).vertices]
    ring = np.vstack([ring, ring[:1]])
    ax.plot(*ring.T, ls='--', lw=0.8, color='0.35', zorder=1,
            transform=ax.transAxes)


def draw(ax, x, y, p, names, near, active, kw, ylabel):
    """Runs of every regime (markers) and, faded by STAR_ALPHA, the
    transitional runs (stars)."""
    ax.set_yscale('log')
    for name, marker in MARKERS.items():
        core = active & (names == name) & ~near
        if not core.any():
            continue
        outline(ax, x[core], y[core])
        ax.scatter(x[core], y[core], c=p[core], marker=marker, s=14,
                   label=name, **kw)
    edge = active & near
    if STAR_ALPHA > 0:
        ax.scatter(x[edge], y[edge], c=p[edge], marker='*', s=36,
                   **{**kw, 'alpha': STAR_ALPHA, 'zorder': 2})
    ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.yaxis.set_minor_formatter(FormatStrFormatter('%g'))
    ax.set_xlabel(f'mean STTC ($\\Delta$ = {STTC_DELTA * 1e3:g} ms)')
    ax.set_ylabel(ylabel)
    style(ax)


def plot(m, names, near, key='cv'):
    """A all active runs; B zoom on the runs of the regimes ZOOM that are
    not transitional (the dotted box of A)."""
    active = ((m['rate'] >= gr.RATE_Q) & np.isfinite(m[key])
              & np.isfinite(m['sttc']) & np.isin(names, list(MARKERS)))
    x, y, p = m['sttc'], m[key], m['power']
    norm = plt.Normalize(0, np.nanmax(p[active]))
    kw = dict(cmap=CMAP, norm=norm, edgecolors='k', linewidths=0.3,
              zorder=3)
    fig, (ax, ax_b) = plt.subplots(1, 2, figsize=(7.0, 3.0),
                                   gridspec_kw=dict(wspace=0.3))

    for a in (ax, ax_b):
        a.set_yscale('log')
    lo, hi = np.min(x[active]), np.max(x[active])
    ax.set_xlim(lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
    ax.set_ylim(np.min(y[active]) / 1.5, np.max(y[active]) * 1.6)
    sub = active & np.isin(names, ZOOM) & ~near
    span = np.ptp(x[sub])
    box_x = (x[sub].min() - 0.15 * span, x[sub].max() + 0.15 * span)
    box_y = (y[sub].min() / 1.15, y[sub].max() * 1.15)
    ax_b.set_xlim(*box_x)
    ax_b.set_ylim(*box_y)
    draw(ax, x, y, p, names, near, active, kw, REGULARITY[key])
    draw(ax_b, x, y, p, names, near, active, kw, REGULARITY[key])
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
              handletextpad=0.2, borderaxespad=0.2)
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP),
                        ax=[ax, ax_b], pad=0.02, fraction=0.03)
    cbar.set_label('oscillatory power (fraction)')
    cbar.outline.set_linewidth(0.5)
    panel_labels(fig, [ax, ax_b], 'AB', same_height=True)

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
    parser.add_argument('--grid', default=gr.GRID_DIR,
                        help=f'folder of the grid, default {gr.GRID_DIR}')
    parser.add_argument('--regularity', choices=list(REGULARITY),
                        default='cv', help='vertical axis, default cv')
    args = parser.parse_args()
    m = gr.read_metrics(args.grid)
    fig = plot(m, *regimes(m), key=args.regularity)
    suffix = gr.suffix(args.grid) + (
        '' if args.regularity == 'cv' else f'_{args.regularity}')
    save(fig, f'Fig_measure_space{suffix}')
