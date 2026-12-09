# Figure: the runs of a (g, eta) grid (sync_reg_toolbox/network/grid.py) in a
# measure space of synchrony and regularity, for three STTC windows, and why
# the STTC of the SI runs turns negative at the widest one.
#   A, C, E  all active runs: mean STTC (horizontal) against the mean ISI
#            CV of the neurons (vertical, log axis; --regularity cv2: the
#            mean CV2 instead), with Delta = 1, 2 and 5 ms (DELTAS)
#   B, D, F  zoom on the AI and SI runs (ZOOM; dotted box of A, C, E),
#            crowded at a mean STTC near 0
#   G        the terms of the STTC of N_PAIRS random pairs of excitatory
#            neurons of the SI and AI reference simulations against
#            Delta: P, the fraction of the spikes of one neuron within
#            Delta of a spike of the other, and T, the fraction of the
#            recording within Delta of a spike of the other (mean over the
#            pairs); vertical lines: the period of the SI rhythm, 1/f_peak,
#            and its half
#   H        distribution of P - T over the pairs of the SI reference
#            simulation (both terms of each pair: P_A - T_B and P_B - T_A)
#            at the three Delta; the term of the STTC, (P - T) / (1 - P T),
#            has its sign
# Every active run is one marker:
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
# that lies in the band around its dominant frequency. The mean STTC at the
# other windows of DELTAS, with the same pairs, is read from
# GRID_DIR/sttc_delta.csv (computed first for the runs it lacks). The
# regimes come from CV2, L_V, PLV and spectral entropy (fig_grid_regimes);
# CV_ISI goes with CV2 and L_V, and the oscillatory power with PLV and
# spectral entropy, so their separation of the regimes is not an
# independent test of the classification; the STTC is not used in it.
#
# Why the STTC of SI is negative at 5 ms (G, H): a spike of the SI rhythm
# (period ~7 ms) falls in a volley, and a neuron fires in about one cycle
# in three. Up to half a period, a window of +-Delta around a spike of B
# takes in more of its volley, and P grows faster than T. Between half a
# period and a period the window reaches into the silence between volleys
# but not yet into the next volley: T keeps growing with Delta, P does not,
# and P < T gives STTC < 0. Past a period it takes in the next volley and
# P grows again.
#
# Run from the repository root:
#   python figures/fig_measure_space.py                   (GRID_DIR, D = 2 ms)
#   python figures/fig_measure_space.py --regularity cv2  (CV2 instead of CV)
# Writes figures/output/Fig_measure_space.svg and .pdf (_cv2 for
# --regularity cv2).

import argparse
import csv
import os
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull

import fig_grid_regimes as gg
import grid_metrics as gr
from settings import (COLORS, DELTA_SWEEP, GRID_DIR, N_PAIRS, SEED,
                      STTC_DELTA, T_START, panel_labels, phase_band, save,
                      simulate, style)

DELTAS = (1e-3, 2e-3, 5e-3)   # s, STTC windows of the rows (STTC_DELTA
                              # among them)
STTC_CSV = os.path.join(GRID_DIR, 'sttc_delta.csv')
TERMS = ('SI', 'AI')       # reference simulations whose STTC terms are
                           # shown (G)
EDGE = 1.0                 # grid steps: closer to another regime is
                           # transitional
STAR_ALPHA = 0.2           # opacity of the transitional runs (0: hidden)
PAD = 0.03                 # widening of the outlines (axes fraction)
REGULARITY = {'cv2': r'$\mathrm{CV}_2$',
              'cv': r'$\mathrm{CV}_{\mathrm{ISI}}$'}
ZOOM = ['AI', 'SI']        # regimes of the zoom panels
MARKERS = {'AI': 'o', 'AR': '^', 'SI': 's', 'SR': 'D'}
CMAP = 'viridis'
ZOOM_TICKS = [0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1, 1.5, 2]   # labelled, zoom
DELTA_SHADES = {1e-3: 0.35, 2e-3: 0.6, 5e-3: 0.95}  # of Reds, in H
DIFF_BINS = np.linspace(-0.4, 0.6, 51)     # P - T, in H


# --- measures ---------------------------------------------------------------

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


def column(delta):
    return f'sttc_{delta * 1e3:g}ms'


def run_sttc(args):
    """Mean STTC of the pairs of grid_metrics.py (N_PAIRS excitatory
    neurons, SEED) of one stored run, at every window of deltas."""
    path, deltas = args
    from sync_reg_toolbox.measures.STTC import sttc_pairs
    from sync_reg_toolbox.network.grid import load_run
    data = load_run(path)
    row = dict(g=float(data['g']), eta=float(data['eta']))
    for delta in deltas:
        row[column(delta)] = np.nanmean(sttc_pairs(
            data['trains_E'], delta, T_START, data['t_end'], N_PAIRS, SEED,
            data['dt']))
    return row


def grid_sttc(m, processes=2):
    """{delta: mean STTC of every run} for DELTAS, from STTC_CSV; the active
    runs it lacks (or all, if a delta is missing) are computed first."""
    fields = ['g', 'eta'] + [column(d) for d in DELTAS]
    rows = {}
    if os.path.exists(STTC_CSV):
        with open(STTC_CSV) as f:
            reader = csv.DictReader(f)
            if all(k in reader.fieldnames for k in fields):
                rows = {(round(float(r['g']), 1), round(float(r['eta']), 1)): r
                        for r in reader}
    key = lambda g, eta: (round(g, 1), round(eta, 1))
    from sync_reg_toolbox.network.grid import run_path
    todo = [(run_path(GRID_DIR, g, eta), DELTAS)
            for g, eta, rate in zip(m['g'], m['eta'], m['rate'])
            if rate >= gr.RATE_Q and key(g, eta) not in rows]
    if todo:
        print(f'Mean STTC at {len(DELTAS)} windows for {len(todo)} runs ...')
        with Pool(processes, maxtasksperchild=1) as pool:
            for row in pool.imap_unordered(run_sttc, todo):
                rows[key(row['g'], row['eta'])] = row
        with open(STTC_CSV, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(sorted(rows.values(),
                                    key=lambda r: (float(r['g']),
                                                   float(r['eta']))))
    return {d: np.array([float(rows[key(g, eta)][column(d)])
                         if key(g, eta) in rows else np.nan
                         for g, eta in zip(m['g'], m['eta'])])
            for d in DELTAS}


def sttc_terms(name, deltas):
    """P and T of the STTC of the pairs of grid_metrics.py in the
    reference simulation name, at every window of deltas: arrays
    (len(deltas), N_PAIRS, 2), the two terms of each pair (P_A with T_B,
    P_B with T_A)."""
    from sync_reg_toolbox.helpers.trains import active_trains, draw_pairs
    from sync_reg_toolbox.measures.STTC import (
        coincidence_fraction, tiling_fraction)
    data = simulate(name)
    dt, t_end = data['dt'], data['t_end']
    trains = active_trains(data['trains_E'], T_START, t_end, dt)
    pairs = draw_pairs(len(trains), N_PAIRS, SEED)
    P = np.empty((len(deltas), len(pairs), 2))
    T = np.empty_like(P)
    for i, delta in enumerate(deltas):
        tiles = [tiling_fraction(ts, delta, T_START, t_end, dt)
                 for ts in trains]
        for k, (a, b) in enumerate(pairs):
            P[i, k] = (coincidence_fraction(trains[a], trains[b], delta, dt),
                       coincidence_fraction(trains[b], trains[a], delta, dt))
            T[i, k] = (tiles[b], tiles[a])
    f_peak, _ = phase_band(data)
    return dict(deltas=np.asarray(deltas), P=P, T=T, f_peak=f_peak)


# --- panels -----------------------------------------------------------------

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


def draw(ax, x, y, p, names, near, active, kw, ylabel, delta, zoom):
    """Runs of every regime (markers) and, faded by STAR_ALPHA, the
    transitional runs (stars)."""
    for name, marker in MARKERS.items():
        core = active & (names == name) & ~near
        if not core.any():
            continue
        outline(ax, x[core], y[core])
        ax.scatter(x[core], y[core], c=p[core], marker=marker, s=12,
                   label=name, **kw)
    edge = active & near
    if STAR_ALPHA > 0:
        ax.scatter(x[edge], y[edge], c=p[edge], marker='*', s=30,
                   **{**kw, 'alpha': STAR_ALPHA, 'zorder': 2})
    # labels: decades over several decades; on a zoom, a few values spread
    # enough apart in log scale not to overlap, the minor ticks unlabelled
    if zoom:
        ax.yaxis.set_major_locator(FixedLocator(ZOOM_TICKS))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(f'Mean STTC ($\\Delta$ = {delta * 1e3:g} ms)')
    ax.set_ylabel(ylabel)
    style(ax)


def measure_row(ax, ax_b, m, x, names, near, active, kw, key, delta):
    """A: all active runs; B: zoom on the runs of the regimes ZOOM that are
    not transitional (the dotted box of A)."""
    y, p = m[key], m['power']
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
    draw(ax, x, y, p, names, near, active, kw, REGULARITY[key], delta, False)
    draw(ax_b, x, y, p, names, near, active, kw, REGULARITY[key], delta,
         True)
    ax.add_patch(plt.Rectangle((box_x[0], box_y[0]), box_x[1] - box_x[0],
                               box_y[1] - box_y[0], fill=False, ls=':',
                               lw=0.8, color='k', zorder=4))
    print(f'Delta = {delta * 1e3:g} ms:')
    for n in MARKERS:
        core = active & (names == n) & ~near
        if core.any():
            print(f"  {n} {core.sum()}: STTC {x[core].min():.3f} .. "
                  f"{x[core].max():.3f}, {key} {y[core].min():.4f} .. "
                  f"{y[core].max():.2f}, Median power "
                  f"{np.nanmedian(p[core]):.2f}")


def terms_panels(ax_g, ax_h, terms):
    """G: mean P and T against Delta; H: P - T over the pairs of SI."""
    for name, d in terms.items():
        c = COLORS[name]
        ms = d['deltas'] * 1e3
        ax_g.plot(ms, d['P'].mean(axis=(1, 2)), color=c, lw=1.2,
                  label=f'{name}: P')
        ax_g.plot(ms, d['T'].mean(axis=(1, 2)), color=c, lw=1.2, ls='--',
                  label=f'{name}: T')
    si = terms['SI']
    period = 1e3 / si['f_peak']
    for x, text in ((period / 2, 'half period'), (period, 'period')):
        ax_g.axvline(x, color=COLORS['SI'], lw=0.6, ls=':')
        ax_g.text(x, 1.0, f' SI {text}', color=COLORS['SI'], rotation=90,
                  va='top', ha='right', transform=ax_g.get_xaxis_transform())
    ax_g.set_xlim(0, si['deltas'][-1] * 1e3)
    ax_g.set_ylim(0, None)
    ax_g.set_xlabel('Coincidence window $\\Delta$ (ms)')
    ax_g.set_ylabel('Fraction (mean over pairs)')
    ax_g.legend(frameon=False, loc='lower right', ncols=2,
                handlelength=1.6, columnspacing=0.8)

    cmap = plt.get_cmap('Reds')
    for delta in DELTAS:
        i = int(np.argmin(np.abs(si['deltas'] - delta)))
        diff = (si['P'][i] - si['T'][i]).ravel()
        ax_h.hist(diff, bins=DIFF_BINS, density=True, histtype='step', lw=1.2,
                  color=cmap(DELTA_SHADES[delta]),
                  label=f'$\\Delta$ = {delta * 1e3:g} ms: '
                        f'{np.mean(diff < 0):.0%} < 0')
    ax_h.axvline(0, color='0.4', lw=0.6, ls='--')
    ax_h.set_xlim(DIFF_BINS[0], DIFF_BINS[-1])
    ax_h.set_xlabel('P $-$ T (pairs of SI)')
    ax_h.set_ylabel('Probability density')
    ax_h.legend(frameon=False, loc='upper right', handlelength=1.4)
    for ax in (ax_g, ax_h):
        style(ax)
    for name, d in terms.items():
        for delta in DELTAS:
            i = int(np.argmin(np.abs(d['deltas'] - delta)))
            P, T = d['P'][i], d['T'][i]
            print(f"{name}, Delta = {delta * 1e3:g} ms: P {P.mean():.3f}, "
                  f"T {T.mean():.3f}, P < T in {np.mean(P < T):.0%} of the "
                  f"terms")


def plot(m, names, near, sttc, terms, key='cv'):
    active = ((m['rate'] >= gr.RATE_Q) & np.isfinite(m[key])
              & np.isin(names, list(MARKERS)))
    norm = plt.Normalize(0, np.nanmax(m['power'][active]))
    kw = dict(cmap=CMAP, norm=norm, edgecolors='k', linewidths=0.3,
              zorder=3)
    fig = plt.figure(figsize=(7.0, 9.4))
    spec = fig.add_gridspec(4, 2, hspace=0.45, wspace=0.3,
                            height_ratios=[1, 1, 1, 1.1])
    rows = [(fig.add_subplot(spec[r, 0]), fig.add_subplot(spec[r, 1]))
            for r in range(len(DELTAS))]
    ax_g, ax_h = fig.add_subplot(spec[3, 0]), fig.add_subplot(spec[3, 1])
    for (ax, ax_b), delta in zip(rows, DELTAS):
        ok = active & np.isfinite(sttc[delta])
        measure_row(ax, ax_b, m, sttc[delta], names, near, ok, kw, key,
                    delta)

    kinds = [('AI', 'o', 4, 1), ('AR', '^', 4, 1), ('SI', 's', 4, 1),
             ('SR', 'D', 3.5, 1)]
    if STAR_ALPHA > 0:
        kinds.append(('Transitional', '*', 6.5, STAR_ALPHA))
    handles = [plt.Line2D([], [], ls='', marker=mk, mfc='0.8', mec='k',
                          mew=0.4, ms=ms, alpha=alpha, label=lb)
               for lb, mk, ms, alpha in kinds]
    fig.legend(handles=handles, loc='lower center', ncols=len(handles),
               frameon=False, handletextpad=0.2, columnspacing=1.2,
               bbox_to_anchor=(0.45, 0.905))
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP),
                        ax=[a for row in rows for a in row], pad=0.02,
                        fraction=0.03, aspect=40)
    cbar.set_label('Oscillatory power (fraction)')
    cbar.outline.set_linewidth(0.5)
    terms_panels(ax_g, ax_h, terms)
    axes = [a for row in rows for a in row] + [ax_g, ax_h]
    panel_labels(fig, axes, 'ABCDEFGH')
    print(f"{active.sum()} active runs, {np.sum(active & near)} "
          "transitional")
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Runs of the (g, eta) grid in the space of mean STTC '
                    '(three windows) and CV2 or ISI CV, and the STTC terms '
                    'of the SI and AI reference simulations')
    parser.add_argument('--regularity', choices=list(REGULARITY),
                        default='cv', help='vertical axis, default cv')
    parser.add_argument('--processes', type=int, default=2,
                        help='for the STTC of runs missing from '
                             'sttc_delta.csv')
    args = parser.parse_args()
    m = gr.read_metrics()
    sttc = grid_sttc(m, args.processes)
    same = np.isfinite(m['sttc'])
    assert np.allclose(sttc[STTC_DELTA][same], m['sttc'][same]), \
        f'{STTC_CSV} does not match the STTC of metrics.csv'
    deltas = np.union1d(DELTA_SWEEP, DELTAS)
    terms = {name: sttc_terms(name, deltas) for name in TERMS}
    fig = plot(m, *regimes(m), sttc, terms, key=args.regularity)
    suffix = '' if args.regularity == 'cv' else f'_{args.regularity}'
    save(fig, f'Fig_measure_space{suffix}')
