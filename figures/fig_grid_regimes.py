# Figure: the regimes of the (g, eta) grid (sync_reg_toolbox/network/grid.py)
# separated where the color maps of the measures change fastest, without
# thresholds on the measures. Left column regularity, right column synchrony:
#   A CV2   B sqrt<PPC> (the plv of grid_metrics.py)   C LV
#   D spectral entropy   (dashed: the borders of the axis of the panel,
#     only those of median rate SHOW_RATE or more)
#   E, F how fast the two maps of the axis change together (color change
#     per grid step, viridis) and in which direction (arrows, pointing up
#     CV2 or sqrt<PPC>, length proportional to the rate); white: the
#     borders, the ridges of this rate (the strong ones, as in A-D)
#   G the regimes between the borders; circles: the reference points (REGIMES
#     of sync_reg_toolbox/network/run_brunel.py), on the map of their delay
#
# Borders, step by step:
# 1. Each map (CV2, LV, sqrt<PPC>, spectral entropy of the runs, from
#    grid_metrics.py) is smoothed over SIGMA grid steps (Gaussian; quiescent
#    runs take the value of the nearest run first) and interpolated
#    (cubic spline), so that its derivatives along g and eta, per grid
#    step, are defined everywhere.
# 2. The two maps of an axis (regularity: CV2 and LV; synchrony:
#    sqrt<PPC> and spectral entropy) are taken as one two-color image. It
#    changes fastest along the leading eigenvector w of the structure tensor
#    sum_i grad(m_i) grad(m_i)^T, at the rate sqrt(lambda), its largest
#    eigenvalue (Di Zenzo 1986), in color units (0 .. 1, as on the maps)
#    per grid step. w is oriented up CV2 (regularity) or sqrt<PPC>
#    (synchrony).
# 3. A border is a ridge of that rate: where it is maximal along w (its
#    derivative along w crosses zero, falling), the multichannel Canny
#    edge (Cumani 1991). Ridges where the color changes by less than
#    MIN_RATE per grid step, or shorter than MIN_LENGTH grid steps, are
#    left out. The ridges are 2D and of both maps together, so a border
#    need not sit at the peak of one map's slope along one cut.
# 4. The borders of an axis cut the plane into pieces. Each piece gets the
#    median of the two smoothed maps of the axis (each scaled to 0 .. 1 over
#    the active plane, entropy reversed), and the pieces fall in two groups
#    at the widest gap between these medians: the higher group is irregular
#    (regularity) or synchronous (synchrony). A piece is thus named by its
#    own values, not by the side of one border it lies on: a weak border
#    inside a region (between two SR pieces, say) leaves both pieces in the
#    same group. The regime is SR, AR, AI or SI by the two axes. Runs are
#    quiescent (Q) below RATE_Q (grid_metrics.py); SI is not split by
#    frequency. A region smaller than MIN_AREA grid steps squared (a sliver
#    where borders of the two axes nearly meet) joins the neighbouring
#    regime it shares the longest border with.
# SIGMA sets the scale of the borders: with less smoothing the weak border
# of the SI corner breaks into noise, with more the borders move towards
# the middle of the broad ramps (CV2 and LV rise steadily from g ~ 3.5).
#
# Reference points: in each region, the run of the grid farthest from every
# border of the region (and from the edges of the plane) is its most
# representative example; the script prints these runs (all of them when
# several are equally far). The reference points (REGIMES of
# sync_reg_toolbox/network/run_brunel.py) are marked on the map of their delay:
# on the D = 2 ms grid, AI, AR and SI are such runs, and SR is the run farthest
# from the borders among the SR runs with noisy volleys (the farther ones,
# g <= 2.4, are deterministic; see REGIMES).
#
# Uses the measures of grid_metrics.py (metrics.csv, computed first if
# missing).
#
# Run from the repository root:
#   python figures/fig_grid_regimes.py                  (GRID_DIR, D = 2 ms)
#   python figures/fig_grid_regimes.py --sigma 1.5      (other scale)
#   python figures/fig_grid_regimes.py --grid data/grid_D2_seed12346
#                                                       (another grid)
# Writes figures/output/Fig_grid_regimes.svg and .pdf (with a suffix for
# another scale or grid, e.g. _sigma1.5 or _grid_D2_seed12346).

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from brian2 import ms
from contourpy import contour_generator
from matplotlib import patheffects
from matplotlib.colors import ListedColormap
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import (binary_dilation, distance_transform_edt,
                           gaussian_filter, label)

import grid_metrics as gr
from sync_reg_toolbox.network.run_brunel import REGIMES
from settings import COLORS as REGIME_COLORS, FONTSIZE, GRID_DIR, \
    panel_labels, save, style

SIGMA = 2.0                # grid steps, smoothing before the derivatives
MIN_RATE = 0.01            # color change per grid step, least for a border
MIN_LENGTH = 1.0           # grid steps, shortest border (shorter: noise)
PROBE = 5                  # fine pixels off a border where its sides are read
MIN_AREA = 4.0             # grid steps squared, smallest region of a regime
                           # (smaller: taken by the neighbouring regime it
                           # shares the longest border with)
SHOW_RATE = 0.05           # color change per grid step, least median along a
                           # border for the figure to draw it (weaker ones
                           # are ripples inside a region; they still cut the
                           # plane)
AXES = {'regularity': ('cv2', 'lv'), 'synchrony': ('plv', 'se')}
SQRT_PPC = r'$\sqrt{\langle\mathrm{PPC}\rangle}$'   # label of 'plv'
REGIME_NAMES = ['Q', 'SR', 'AR', 'AI', 'SI']
COLORS = {'Q': '0.88', **REGIME_COLORS}
AXIS_OF = {key: axis for axis, keys in AXES.items() for key in keys}
NAMES = {'cv2': 'CV$_2$', 'lv': '$L_V$', 'plv': SQRT_PPC,
         'se': 'Spectral entropy'}
PLAIN = {'cv2': 'CV2', 'lv': 'LV', 'plv': 'sqrt<PPC>', 'se': 'entropy'}
HIGH = {'cv2': 1, 'lv': 1, 'plv': 1, 'se': -1}    # sign of the irregular or
                                                  # synchronous side
OUTLINE = [patheffects.withStroke(linewidth=2.6, foreground='w')]
LABEL_OUTLINE = [patheffects.withStroke(linewidth=2.2, foreground='w')]
REFERENCE_MARK = dict(ls='', marker='o', ms=3.0, mfc='w', mec='k', mew=0.8,
                      path_effects=[patheffects.withStroke(linewidth=1.5,
                                                           foreground='w')])

FINE, G_LIM, ETA_LIM = gr.FINE, gr.G_LIM, gr.ETA_LIM


# --- borders --------------------------------------------------------------

def smooth_map(m, key, sigma):
    """A measure smoothed over sigma grid steps on a FINE x FINE grid over
    G_LIM x ETA_LIM (rows = eta), and its derivatives per grid step along g
    and eta. Quiescent runs take the value of the nearest run first, and the
    grid is extended to G_LIM x ETA_LIM with the values at its edge."""
    G, E, grid = gr.as_grid(m, m[key])
    nearest = distance_transform_edt(np.isnan(grid), return_distances=False,
                                     return_indices=True)
    dg, de = G[1] - G[0], E[1] - E[0]
    steps = lambda d, step: max(int(round(d/step)), 0)
    pad = ((steps(E[0] - ETA_LIM[0], de), steps(ETA_LIM[1] - E[-1], de)),
           (steps(G[0] - G_LIM[0], dg), steps(G_LIM[1] - G[-1], dg)))
    grid = np.pad(grid[tuple(nearest)], pad, mode='edge')
    smooth = gaussian_filter(grid, sigma, mode='nearest')
    spline = RectBivariateSpline(np.arange(grid.shape[0]),
                                 np.arange(grid.shape[1]), smooth)
    rows = np.clip((np.linspace(*ETA_LIM, FINE) - E[0])/de + pad[0][0],
                   0, grid.shape[0] - 1)
    cols = np.clip((np.linspace(*G_LIM, FINE) - G[0])/dg + pad[1][0],
                   0, grid.shape[1] - 1)
    return (spline(rows, cols), spline(rows, cols, dy=1),
            spline(rows, cols, dx=1))


def edge_rate(channels):
    """Rate of change of the image of several maps per grid step, and its
    direction (g and eta components), pointing up the first map."""
    S_gg = sum(d_g**2 for _, d_g, _ in channels)
    S_ee = sum(d_eta**2 for _, _, d_eta in channels)
    S_ge = sum(d_g*d_eta for _, d_g, d_eta in channels)
    lam = (S_gg + S_ee)/2 + np.sqrt(((S_gg - S_ee)/2)**2 + S_ge**2)
    angle = np.arctan2(2*S_ge, S_gg - S_ee)/2
    w_g, w_eta = np.cos(angle), np.sin(angle)
    up = np.where(w_g*channels[0][1] + w_eta*channels[0][2] < 0, -1, 1)
    return np.sqrt(lam), w_g*up, w_eta*up


def ridges(rate, w_g, w_eta, step_px):
    """Borders: lines of (g, eta) where rate is maximal along w, at
    MIN_RATE or more, at least MIN_LENGTH grid steps (of step_px fine
    pixels) long."""
    d_eta, d_g = np.gradient(rate)          # per fine pixel (same along g
    slope = d_g*w_g + d_eta*w_eta           # and eta in grid steps)
    c_eta, c_g = np.gradient(slope)
    peak = (c_g*w_g + c_eta*w_eta < 0) & (rate >= MIN_RATE)
    lines = contour_generator(np.linspace(*G_LIM, FINE),
                              np.linspace(*ETA_LIM, FINE),
                              np.ma.masked_where(~peak, slope)).lines(0)
    length = lambda line: np.hypot(*map(np.diff, pixels(line))).sum()
    return [line for line in lines if length(line) >= MIN_LENGTH*step_px]


def pixels(points):
    """Fine-grid (row, column) of (g, eta) points."""
    col = (points[:, 0] - G_LIM[0])/(G_LIM[1] - G_LIM[0])*(FINE - 1)
    row = (points[:, 1] - ETA_LIM[0])/(ETA_LIM[1] - ETA_LIM[0])*(FINE - 1)
    return row, col


def raster(line):
    """Fine-grid pixels on a line (8-connected, so that 4-connected pieces
    cannot cross it)."""
    row, col = pixels(line)
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(row), np.diff(col)))])
    t = np.arange(0, s[-1] + 0.25, 0.25)
    on = np.zeros((FINE, FINE), bool)
    on[np.rint(np.interp(t, s, row)).astype(int),
       np.rint(np.interp(t, s, col)).astype(int)] = True
    return on


def grid_step(m):
    """Fine pixels per grid step (the same along g and eta)."""
    return (FINE - 1)*np.diff(np.unique(m['g']))[0]/(G_LIM[1] - G_LIM[0])


def borders(m, sigma):
    """Per axis: the border lines, the rate of change of its two maps and
    its direction, and the two smoothed maps (signed so that higher is more
    irregular or synchronous)."""
    out = {}
    for axis, keys in AXES.items():
        maps = [smooth_map(m, k, sigma) for k in keys]
        rate, w_g, w_eta = edge_rate(maps)
        out[axis] = dict(rate=rate, w=(w_g, w_eta),
                         maps=[HIGH[k]*z for k, (z, _, _) in zip(keys, maps)],
                         lines=ridges(rate, w_g, w_eta, grid_step(m)))
    return out


def high_pieces(lines, maps, active):
    """Points of the active plane in the pieces cut by the lines whose maps
    are high: the pieces split in two groups at the widest gap between their
    medians of the maps (each scaled to 0 .. 1 over the active plane)."""
    cut = np.zeros((FINE, FINE), bool)
    for line in lines:
        cut |= raster(line)
    pieces, n = label(active & ~cut)
    if n < 2:
        return np.zeros((FINE, FINE), bool)
    nearest = distance_transform_edt(pieces == 0, return_distances=False,
                                     return_indices=True)
    pieces = np.where(active, pieces[tuple(nearest)], 0)
    score = np.mean([(z - z[active].min())/np.ptp(z[active]) for z in maps],
                    axis=0)
    median = np.array([np.median(score[pieces == k])
                       for k in range(1, n + 1)])
    order = np.sort(median)
    cut_at = order[np.argmax(np.diff(order)) + 1]
    return np.isin(pieces, 1 + np.flatnonzero(median >= cut_at))


def merge_islands(codes, min_px):
    """codes with every region (connected, of one regime) smaller than
    min_px fine pixels given to the regime it shares the longest border
    with, smallest regions first."""
    codes = codes.copy()
    while True:
        regions = []
        for k in np.unique(codes):
            pieces, n = label(codes == k)
            sizes = np.bincount(pieces.ravel())[1:]
            regions += [(sizes[j], pieces == j + 1) for j in range(n)
                        if sizes[j] < min_px]
        if not regions:
            return codes
        size, region = min(regions, key=lambda r: r[0])
        ring = binary_dilation(region) & ~region
        codes[region] = np.bincount(codes[ring]).argmax()


def classify(found, quiet, min_px=0):
    """Index in REGIME_NAMES of every point of the fine grid; regions
    smaller than min_px fine pixels join a neighbour (merge_islands)."""
    active = ~quiet
    high = {axis: high_pieces(b['lines'], b['maps'], active)
            for axis, b in found.items()}
    irregular, sync = high['regularity'], high['synchrony']
    regime = np.where(irregular, np.where(sync, 'SI', 'AI'),
                      np.where(sync, 'SR', 'AR'))
    regime[quiet] = 'Q'
    return merge_islands(np.vectorize(REGIME_NAMES.index)(regime), min_px)


def deepest_runs(m, a):
    """Per regime: the runs farthest from every border of its region (and
    from the edges of the plane), all of them if several are equally far,
    and that distance in grid steps."""
    r, c = pixels(np.column_stack([m['g'], m['eta']]))
    r, c = np.rint(r).astype(int), np.rint(c).astype(int)
    out = {}
    for k, name in enumerate(REGIME_NAMES):
        inside = a['codes'] == k
        if name == 'Q' or not inside.any():
            continue
        depth = distance_transform_edt(np.pad(inside, 1))[1:-1, 1:-1]
        depth = depth[r, c]/grid_step(m)
        best = np.flatnonzero(np.isclose(depth, depth.max()))
        out[name] = ([(m['g'][i], m['eta'][i]) for i in best], depth.max())
    return out


# --- sides of a border -----------------------------------------------------

def on_border(line, Z, quiet):
    """Values of the map Z on the points of a border off the quiescent
    runs."""
    row, col = pixels(line)
    r, c = np.rint(row).astype(int), np.rint(col).astype(int)
    keep = ~quiet[r, c]
    return Z[r[keep], c[keep]]


def side_names(line, w, codes):
    """'low | high': the regimes on the two sides of a border (at most of
    its points), the side w points to (more irregular or synchronous)
    last."""
    row, col = pixels(line)
    r, c = np.rint(row).astype(int), np.rint(col).astype(int)
    names = []
    for sign in (-1, 1):
        probe_r = np.clip(np.rint(row + sign*PROBE*w[1][r, c]), 0, FINE - 1)
        probe_c = np.clip(np.rint(col + sign*PROBE*w[0][r, c]), 0, FINE - 1)
        k = codes[probe_r.astype(int), probe_c.astype(int)]
        k = k[k != REGIME_NAMES.index('Q')]
        names.append(REGIME_NAMES[np.bincount(k).argmax()] if k.size
                     else 'Q')
    return ' | '.join(names)


# --- figures --------------------------------------------------------------

def analyse(m, sigma):
    """Maps, borders and regimes on the fine grid."""
    log_rate = np.log10(np.maximum(m['rate'], 1e-3))
    quiet = 10**gr.fine_map(m, log_rate) < gr.RATE_Q
    found = borders(m, sigma)
    codes = classify(found, quiet, MIN_AREA*grid_step(m)**2)
    return dict(quiet=quiet, found=found, codes=codes,
                fine={key: gr.fine_map(m, m[key]) for key in AXIS_OF},
                rate=edge_rate([smooth_map(m, key, sigma)
                                for key in AXIS_OF])[0])


def run_codes(m, a):
    """Regime of every run: of its point on the fine grid."""
    r, c = pixels(np.column_stack([m['g'], m['eta']]))
    return a['codes'][np.rint(r).astype(int), np.rint(c).astype(int)]


def show_map(ax, fig, Z, cmap, label, norm=None, vmin=None, vmax=None):
    cmap = plt.get_cmap(cmap).copy()
    cmap.set_bad(COLORS['Q'])                     # quiescent
    image = ax.imshow(Z, origin='lower', extent=(*G_LIM, *ETA_LIM),
                      aspect='auto', cmap=cmap, norm=norm, vmin=vmin,
                      vmax=vmax, interpolation='nearest')
    bar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.03)
    bar.set_label(label)
    bar.ax.tick_params(labelsize=FONTSIZE)
    bar.outline.set_visible(False)
    return bar


def regime_map(ax, fig, codes, reference_points=None):
    """Regions of codes in their colors, each named at its reference point
    (a circle, from reference_points: {regime: (g, eta)}) or else at its
    deepest point, and a color bar of the regimes, the size of the color
    bars of the other panels."""
    cmap = ListedColormap([COLORS[r] for r in REGIME_NAMES])
    image = ax.imshow(codes, origin='lower', extent=(*G_LIM, *ETA_LIM),
                      aspect='auto', cmap=cmap, vmin=-0.5,
                      vmax=len(REGIME_NAMES) - 0.5, interpolation='nearest')
    reference_points = reference_points or {}
    g_fine, eta_fine = np.linspace(*G_LIM, FINE), np.linspace(*ETA_LIM, FINE)
    text = dict(fontsize=FONTSIZE, fontweight='bold', ha='center',
                path_effects=LABEL_OUTLINE)
    for k, r in enumerate(REGIME_NAMES):
        inside = codes == k
        if inside.sum() < 0.002*codes.size:
            continue
        if r in reference_points:
            g, eta = reference_points[r]
            ax.plot(g, eta, zorder=5, **REFERENCE_MARK)
            below = eta > 0.75*ETA_LIM[1]       # its name inside the panel
            ax.text(g, eta - 0.17 if below else eta + 0.17, r, zorder=5,
                    va='top' if below else 'bottom', **text)
        else:
            depth = distance_transform_edt(np.pad(inside, 1))[1:-1, 1:-1]
            row, col = np.unravel_index(np.argmax(depth), depth.shape)
            ax.text(g_fine[col], eta_fine[row], r, va='center', **text)
    bar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.03)
    bar.set_ticks(range(len(REGIME_NAMES)), labels=REGIME_NAMES)
    bar.ax.tick_params(labelsize=FONTSIZE, length=0)
    bar.outline.set_visible(False)


def strong(b, quiet):
    """The borders of an axis whose median rate of change, over the active
    plane, is SHOW_RATE or more."""
    out = []
    for line in b['lines']:
        row, col = pixels(line)
        at = np.rint(row).astype(int), np.rint(col).astype(int)
        rate = b['rate'][at][~quiet[at]]
        if rate.size and np.median(rate) >= SHOW_RATE:
            out.append(line)
    return out


def draw_lines(ax, lines, quiet, color='k', outline=False):
    """Border lines, left out over the quiescent runs: dashed, or solid and
    outlined in white to show on dark ground."""
    for line in lines:
        row, col = pixels(line)
        off = quiet[np.rint(row).astype(int), np.rint(col).astype(int)]
        ax.plot(np.where(off, np.nan, line[:, 0]), line[:, 1], color=color,
                lw=1.0 if outline else 0.8, ls='-' if outline else '--',
                path_effects=OUTLINE if outline else None)


def gradient_map(ax, fig, b, quiet, vmax, steps):
    """Rate of change of the two maps of an axis (viridis), its direction
    every two grid steps (arrows, pointing up CV2 or sqrt<PPC>, as long as
    the two grid steps at the rate vmax, none below MIN_RATE) and its
    ridges, the borders (white).
    steps: the grid steps along g and eta."""
    show_map(ax, fig, np.where(quiet, np.nan, b['rate']), 'viridis',
             'Change per grid step', vmin=0, vmax=vmax)
    d_g, d_eta = 2*steps[0], 2*steps[1]
    g = np.arange(G_LIM[0] + d_g/2, G_LIM[1], d_g)
    eta = np.arange(ETA_LIM[0] + d_eta/2, ETA_LIM[1], d_eta)
    G, E = np.meshgrid(g, eta)
    row, col = pixels(np.column_stack([G.ravel(), E.ravel()]))
    at = (np.rint(row).astype(int), np.rint(col).astype(int))
    rate = b['rate'][at]
    on = ~quiet[at] & (rate >= MIN_RATE)     # no dots where it is flat
    w_g, w_eta = (w[at] for w in b['w'])
    # w is a direction in grid steps: (w_g, w_eta) grid steps are
    # (w_g*d_g, w_eta*d_eta)/2 in g and eta
    length = 0.9*rate/vmax
    ax.quiver(G.ravel()[on], E.ravel()[on], (length*w_g*d_g)[on],
              (length*w_eta*d_eta)[on], color='w', angles='xy',
              scale_units='xy', scale=1, width=0.005, headwidth=3.5,
              headlength=4, headaxislength=3.5, zorder=3)
    draw_lines(ax, strong(b, quiet), quiet, color='w')


def plot(m, D, sigma, a):
    quiet, fine, found = a['quiet'], a['fine'], a['found']
    masked = lambda Z: np.where(quiet, np.nan, Z)

    fig = plt.figure(figsize=(7.0, 8.6))
    spec = fig.add_gridspec(4, 4)
    axes = np.array([[fig.add_subplot(spec[r, :2]),
                      fig.add_subplot(spec[r, 2:])] for r in range(3)])
    ax_reg = fig.add_subplot(spec[3, 1:3])
    (ax_cv2, ax_plv), (ax_lv, ax_se), (ax_grad_r, ax_grad_s) = axes
    show_map(ax_cv2, fig, masked(fine['cv2']), 'Blues', '', vmin=0, vmax=1)
    show_map(ax_lv, fig, masked(fine['lv']), 'Blues', '', vmin=0, vmax=1)
    show_map(ax_plv, fig, masked(fine['plv']), 'Purples', '', vmin=0, vmax=1)
    show_map(ax_se, fig, masked(fine['se']), 'Purples_r', '', vmin=0, vmax=1)
    for ax in (ax_cv2, ax_lv):
        draw_lines(ax, strong(found['regularity'], quiet), quiet)
    for ax in (ax_plv, ax_se):
        draw_lines(ax, strong(found['synchrony'], quiet), quiet)
    vmax = max(np.nanmax(masked(b['rate'])) for b in found.values())
    steps = (np.diff(np.unique(m['g']))[0], np.diff(np.unique(m['eta']))[0])
    gradient_map(ax_grad_r, fig, found['regularity'], quiet, vmax, steps)
    gradient_map(ax_grad_s, fig, found['synchrony'], quiet, vmax, steps)
    reference_points = {name: (p['g'], p['eta'])
                        for name, p in REGIMES.items()
                        if np.isclose(float(p['D']/ms), D)}
    regime_map(ax_reg, fig, a['codes'], reference_points)

    ax_cv2.set_title('CV$_2$', fontsize=FONTSIZE)
    ax_lv.set_title('$L_V$', fontsize=FONTSIZE)
    ax_plv.set_title(SQRT_PPC, fontsize=FONTSIZE)
    ax_se.set_title('Spectral entropy', fontsize=FONTSIZE)
    ax_grad_r.set_title('Gradient of CV$_2$ and $L_V$', fontsize=FONTSIZE)
    ax_grad_s.set_title(f'Gradient of {SQRT_PPC} and spectral entropy',
                        fontsize=FONTSIZE)
    ax_reg.set_title('Regimes', fontsize=FONTSIZE)
    for ax in [*axes.ravel(), ax_reg]:
        ax.set_xlim(*G_LIM)
        ax.set_ylim(*ETA_LIM)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_yticks([0, 1, 2, 3, 4])
        style(ax)
    for ax in (ax_grad_r, ax_grad_s, ax_reg):
        ax.set_xlabel(r'Relative inhibition $g$')
    for ax in axes[:2].ravel():
        ax.tick_params(labelbottom=False)
    for ax in (*axes[:, 0], ax_reg):
        ax.set_ylabel(r'External drive $\eta$')
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    fig.canvas.draw()
    for ax, name in zip(axes[0], ('Regularity', 'Synchrony')):
        box = ax.get_position()
        fig.text((box.x0 + box.x1)/2, box.y1 + 0.035, name, ha='center',
                 va='bottom', fontsize=FONTSIZE + 1, fontweight='bold')
    for row, letters in zip(axes, ('AB', 'CD', 'EF')):
        panel_labels(fig, row, letters, same_height=True)
    panel_labels(fig, [ax_reg], 'G')
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Regimes of the (g, eta) grid separated along the '
                    'steepest changes of the CV2, LV, sqrt<PPC> and spectral '
                    'entropy maps')
    parser.add_argument('--sigma', type=float, default=SIGMA,
                        help=f'smoothing in grid steps, default {SIGMA:g}')
    parser.add_argument('--grid', default=GRID_DIR,
                        help=f'folder of the grid, default {GRID_DIR}')
    args = parser.parse_args()
    m = gr.read_metrics(args.grid)
    D = gr.grid_delay(args.grid)
    a = analyse(m, args.sigma)
    codes = run_codes(m, a)
    fig = plot(m, D, args.sigma, a)

    print('borders (values on them: median, 10-90%):')
    for axis, b in a['found'].items():
        for line in b['lines']:
            values = {k: on_border(line, a['fine'][k], a['quiet'])
                      for k in AXES[axis]}
            if not values[AXES[axis][0]].size:
                continue
            print(f"  {axis} {side_names(line, b['w'], a['codes']):9s} "
                  f"g {line[:, 0].min():.1f}..{line[:, 0].max():.1f}, eta "
                  f"{line[:, 1].min():.1f}..{line[:, 1].max():.1f}: " +
                  ', '.join(f"{PLAIN[k]} {np.median(v):.2f} "
                            f"({np.percentile(v, 10):.2f}..{np.percentile(v, 90):.2f})"
                            for k, v in values.items()))
    print('runs per regime: ' + ', '.join(
        f"{r} {np.sum(codes == k)}" for k, r in enumerate(REGIME_NAMES)))
    print('runs farthest from the borders of each region (grid steps):')
    for name, (runs, depth) in deepest_runs(m, a).items():
        reference = REGIMES[name]
        mark = ''
        if np.isclose(float(reference['D']/ms), D):
            taken = (reference['g'], reference['eta'])
            mark = ('  <- reference point' if any(np.allclose(run, taken)
                                                  for run in runs)
                    else f'  (reference point {taken} is not among them)')
        print(f"  {name}: " + ', '.join(f"g {g:g} eta {eta:g}"
                                       for g, eta in runs)
              + f" ({depth:.2f}){mark}")
    suffix = '' if args.sigma == SIGMA else f'_sigma{args.sigma:g}'
    if os.path.normpath(args.grid) != os.path.normpath(GRID_DIR):
        suffix += '_' + os.path.basename(os.path.normpath(args.grid))
    save(fig, f'Fig_grid_regimes{suffix}')
