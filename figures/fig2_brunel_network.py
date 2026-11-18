# Figure: architecture of the Brunel network and its (g, eta) control grid.
#   A  sparse recurrent E-I network with external Poisson drive: weights J
#      and -gJ, connection probability epsilon, delay D
#   B  what J, -gJ and D mean: the membrane-potential jump caused by one
#      excitatory or inhibitory spike after the delay D
#   C  the (g, eta) plane with the phase diagram of Brunel (2000), Fig. 2C
#      (D = 2 ms): regions of the SR, AR, AI and SI regimes, with colors
#      blending gradually across the borders between them
#
# Run from the repository root:
#   python figures/fig2_brunel_network.py
# Writes figures/output/Fig2_brunel_network.pdf and .png.

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from scipy.ndimage import uniform_filter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'output')      # the figures (PDF and PNG)

E_COLOR, I_COLOR, EXT_COLOR = 'C0', 'C3', '0.35'
FONTSIZE = 8
plt.rcParams.update({'font.size': FONTSIZE, 'axes.labelsize': FONTSIZE,
                     'xtick.labelsize': FONTSIZE, 'ytick.labelsize': FONTSIZE})


def style(ax):
    for spine in ('right', 'top'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE)


def panel_labels(fig, axes_letters, pad=0.03):
    """Panel letters at the same height, above the tallest panel, each at
    the left edge of its panel (including its labels and annotations)."""
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    boxes = {letter: to_fig.transform(ax.get_tightbbox(renderer))
             for ax, letter in axes_letters}
    top = max(box[1, 1] for box in boxes.values()) + pad
    for letter, box in boxes.items():
        fig.text(box[0, 0], top, letter, fontsize=10, fontweight='bold',
                 va='bottom', ha='left')


# --- A: network diagram -----------------------------------------------------

def population(ax, center, radius, color, n_cells, rng, label, sub,
               label_y):
    ax.add_patch(Circle(center, radius, facecolor=color, alpha=0.12,
                        edgecolor=color, lw=1.5))
    # a few neurons inside, with sparse random connections between them;
    # positions drawn at random but at least min_gap apart, so that no two
    # dots overlap
    min_gap = 0.028
    xy = []
    while len(xy) < n_cells:
        r = radius * 0.80 * np.sqrt(rng.random())
        a = 2 * np.pi * rng.random()
        p = (center[0] + r * np.cos(a), center[1] + r * np.sin(a))
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) >= min_gap for q in xy):
            xy.append(p)
    xy = np.array(xy)
    for i in range(n_cells):
        for j in range(n_cells):
            if i != j and rng.random() < 0.06:
                ax.plot(*zip(xy[i], xy[j]), color=color, lw=0.3, alpha=0.5)
    ax.plot(xy[:, 0], xy[:, 1], 'o', color=color, markersize=2.2)
    ax.text(center[0], label_y, label, ha='center', va='top', fontsize=9,
            color=color, fontweight='bold')
    ax.text(center[0], label_y - 0.06, sub, ha='center', va='top',
            fontsize=FONTSIZE)


def connection(ax, start, end, color, inhibitory, rad, label, label_xy):
    """Curved projection; excitatory ends in an arrowhead, inhibitory in a
    round end, as usual in circuit diagrams."""
    style_ = '-' if inhibitory else '-|>'
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style_,
                                 connectionstyle=f'arc3,rad={rad}',
                                 mutation_scale=9, color=color, lw=1.2,
                                 shrinkA=0, shrinkB=0))
    if inhibitory:
        ax.plot(*end, 'o', color=color, markersize=4)
    ax.text(*label_xy, label, ha='center', va='center', fontsize=FONTSIZE,
            color=color)


def self_loop(ax, center, radius, color, inhibitory, label, side):
    """Recurrent connections within a population, drawn as a loop on its
    outer side (side = -1 left, +1 right)."""
    mid = 0 if side > 0 else np.pi
    a0, a1 = mid - side * np.deg2rad(28), mid + side * np.deg2rad(28)
    start = (center[0] + radius * np.cos(a0), center[1] + radius * np.sin(a0))
    end = (center[0] + radius * np.cos(a1), center[1] + radius * np.sin(a1))
    connection(ax, start, end, color, inhibitory, rad=1.9 * side, label=label,
               label_xy=(center[0] + side * (radius + 0.06),
                         center[1] + radius * 0.75 + 0.06))


def network_panel(ax, rng):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.0)
    ax.set_aspect('equal')
    ax.axis('off')
    e_c, e_r = (0.32, 0.50), 0.17          # area ratio 4 : 1 (N_E : N_I)
    i_c, i_r = (0.76, 0.50), 0.085
    label_y = e_c[1] - e_r - 0.035        # same height for both populations
    population(ax, e_c, e_r, E_COLOR, 26, rng, 'E', r'$N_E = 0.8N$', label_y)
    population(ax, i_c, i_r, I_COLOR, 7, rng, 'I', r'$N_I = 0.2N$', label_y)

    # recurrent projections, all with probability epsilon and delay D
    self_loop(ax, e_c, e_r, E_COLOR, False, r'$+J$', side=-1)
    self_loop(ax, i_c, i_r, I_COLOR, True, r'$-gJ$', side=1)
    connection(ax, (e_c[0] + e_r * 0.90, e_c[1] + e_r * 0.42),
               (i_c[0] - i_r * 0.80, i_c[1] + i_r * 0.60), E_COLOR, False,
               rad=-0.3, label=r'$+J$', label_xy=(0.565, 0.665))
    connection(ax, (i_c[0] - i_r * 0.80, i_c[1] - i_r * 0.60),
               (e_c[0] + e_r * 0.90, e_c[1] - e_r * 0.42), I_COLOR, True,
               rad=-0.3, label=r'$-gJ$', label_xy=(0.565, 0.335))

    # external Poisson drive onto every neuron
    x0, x1, y0, y1 = 0.03, 0.98, 0.84, 0.98
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle='round,pad=0.008', facecolor='white',
                                edgecolor=EXT_COLOR, lw=1, clip_on=False))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2,
            'external Poisson input to every neuron:\n'
            r'$C_E$ sources at $\nu_{ext} = \eta\,\nu_{thr}$, weight $+J$',
            ha='center', va='center', fontsize=FONTSIZE - 1.5,
            color=EXT_COLOR)
    for target, r in ((e_c, e_r), (i_c, i_r)):
        ax.add_patch(FancyArrowPatch((target[0], y0), (target[0], target[1] + r),
                                     arrowstyle='-|>', mutation_scale=9,
                                     color=EXT_COLOR, lw=1, ls='--',
                                     shrinkA=1, shrinkB=0))

    ax.text(0.54, 0.02,
            r'each neuron: $C_E = \epsilon N_E$ excitatory and '
            r'$C_I = \epsilon N_I$' '\n'
            r'inhibitory recurrent inputs, all with delay $D$',
            ha='center', va='bottom', fontsize=FONTSIZE - 1)


# --- B: one excitatory or inhibitory spike ----------------------------------

def psp_panel(ax_e, ax_i):
    """Schematic (not to scale): the delay is drawn longer than 2 ms."""
    tau_m, D = 12.0, 5.0
    t = np.linspace(-3, 30, 600)
    for ax, jump, color, name in ((ax_e, 1.0, E_COLOR, r'$+J$'),
                                  (ax_i, -1.6, I_COLOR, r'$-gJ$')):
        v = np.where(t >= D, jump * np.exp(-(t - D) / tau_m), 0.0)
        ax.axhline(0, color='0.8', lw=0.6, zorder=0)
        ax.plot(t, v, color='k', lw=1.2)
        # presynaptic spike at t = 0, drawn above the trace
        tick = (1.5, 1.85) if jump > 0 else (0.9, 1.25)
        ax.plot([0, 0], tick, color=color, lw=2)
        ax.text(-0.8, np.mean(tick), 'spike', ha='right', va='center',
                fontsize=FONTSIZE - 1, color=color)
        # delay D, between the spike and the jump
        y_d = 1.25 if jump > 0 else 0.6
        ax.annotate('', xy=(D, y_d), xytext=(0, y_d),
                    arrowprops=dict(arrowstyle='<->', lw=0.8, color='0.3',
                                    shrinkA=0, shrinkB=0))
        ax.text(D / 2, y_d - 0.22, '$D$', ha='center', va='top',
                fontsize=FONTSIZE)
        ax.plot([D, D], [0, y_d], color='0.6', lw=0.6, ls=':')
        # size of the jump
        ax.annotate('', xy=(D + 1.0, jump), xytext=(D + 1.0, 0),
                    arrowprops=dict(arrowstyle='<->', lw=0.8, color=color,
                                    shrinkA=0, shrinkB=0))
        ax.text(D + 1.8, jump * (0.5 if jump > 0 else 0.3), name, ha='left',
                va='center', fontsize=FONTSIZE, color=color)
        ax.text(29, 0.75 if jump > 0 else -1.25, r'decay, $\tau_m$',
                ha='right', va='center', fontsize=FONTSIZE - 1, color='0.3')
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_xlim(-7, 30)
        for spine in ('right', 'top', 'left'):
            ax.spines[spine].set_visible(False)
        ax.set_ylabel(r'$\Delta V_i$', fontsize=FONTSIZE)
    ax_e.set_ylim(-0.3, 2.0)
    ax_i.set_ylim(-1.9, 1.35)
    ax_i.set_xlabel('time (schematic)', fontsize=FONTSIZE)
    # titles centered over the whole panel, y label included, to keep clear
    # of the y label of panel C
    ax_e.set_title('presynaptic excitatory spike', fontsize=FONTSIZE,
                   color=E_COLOR, x=0.4)
    ax_i.set_title('presynaptic inhibitory spike', fontsize=FONTSIZE,
                   color=I_COLOR, x=0.4)


# --- C: (g, eta) grid over Brunel's phase diagram --------------------------

# boundaries of Brunel (2000), Fig. 2C (D = 2 ms), traced by eye as (g, eta)
# points; theory for an infinite network with fixed in-degrees
SR_AR = np.array([(0.0, 2.00), (0.5, 1.75), (1.0, 1.50), (1.5, 1.28),
                  (2.0, 1.12), (2.5, 1.02), (3.0, 0.95), (3.5, 0.92),
                  (4.0, 0.90), (4.25, 0.88)])
AI_SI_SLOW = np.array([(4.25, 0.88), (4.5, 0.97), (5.0, 1.06), (5.5, 1.10),
                       (6.0, 1.14), (6.5, 1.17), (7.0, 1.20), (7.5, 1.24),
                       (8.0, 1.28)])
AI_SI_FAST = np.array([(5.25, 4.3), (5.4, 3.5), (5.6, 3.1), (6.0, 2.55),
                       (6.5, 2.2), (7.0, 1.97), (7.5, 1.8), (8.0, 1.65)])
SR_DASHED = np.array([(4.25, 0.88), (5.0, 0.84), (6.0, 0.80), (7.0, 0.77),
                      (8.0, 0.75)])       # continuation of the SR line
ETA_DOTTED = 0.73                         # dotted line of the original figure
G_AR_AI = 4.0                             # no sharp AR/AI line in the original
REGION_COLORS = {'SR': ('k', 0.13), 'AR': ('#FFC107', 0.28),
                 'AI': ('C0', 0.18), 'SI_fast': ('C3', 0.28),
                 'SI_slow': ('C3', 0.13)}
# the colors change gradually across every border between regions: the
# region map is averaged over a box this wide in g (and as wide on the page
# along eta), so that AR turns linearly into AI over g = 3.5 to 4.5
TRANSITION_G = 1.0


def curve(points, g):
    return np.interp(g, points[:, 0], points[:, 1])


def region_map(g, eta, top):
    """Index into REGION_COLORS of the region at each (g, eta)."""
    keys = list(REGION_COLORS)
    lower = np.where(g < AI_SI_SLOW[0, 0], curve(SR_AR, g),
                     curve(AI_SI_SLOW, g))
    fast = np.where(g < AI_SI_FAST[0, 0], top,
                    np.minimum(curve(AI_SI_FAST, g), top))
    left = g < G_AR_AI
    return np.select(
        [left & (eta < curve(SR_AR, g)), left,
         (eta < lower) & (g < AI_SI_SLOW[0, 0]), eta < lower, eta < fast],
        [keys.index(k) for k in ('SR', 'AR', 'SR', 'SI_slow', 'AI')],
        default=keys.index('SI_fast'))


def region_colors(ax, top, g_max=8.0, step=0.005):
    """Regions colored as an image, blended across their borders."""
    g = np.arange(0, g_max + step, step)
    eta = np.arange(ETA_DOTTED, top + step, step)
    regions = region_map(*np.meshgrid(g, eta), top)
    # box height in eta with the same length on the page as TRANSITION_G
    box = ax.get_position()
    fig_w, fig_h = ax.figure.get_size_inches()
    transition_eta = (TRANSITION_G * (box.width * fig_w) / g_max
                      * top / (box.height * fig_h))
    size = (round(transition_eta / step), round(TRANSITION_G / step))
    image = np.zeros(regions.shape + (3,))
    for k, (color, alpha) in enumerate(REGION_COLORS.values()):
        weight = uniform_filter((regions == k).astype(float), size,
                                mode='nearest')
        rgb = 1 - alpha * (1 - np.array(to_rgb(color)))   # on white
        image += weight[..., None] * rgb
    ax.imshow(np.clip(image, 0, 1), origin='lower', aspect='auto',
              interpolation='bilinear',
              extent=(g[0], g[-1], eta[0], eta[-1]), zorder=0)


def grid_panel(ax):
    top = 4.3
    region_colors(ax, top)

    # boundaries, drawn as in the original figure but faded, so as not to
    # hide the gradual transitions
    for points in (SR_AR, AI_SI_SLOW, AI_SI_FAST):
        ax.plot(points[:, 0], points[:, 1], color='k', lw=1, alpha=0.35)
    ax.plot(SR_DASHED[:, 0], SR_DASHED[:, 1], color='k', lw=0.8, ls='--',
            alpha=0.35)
    ax.axhline(ETA_DOTTED, color='k', lw=0.8, ls=':')

    outline = [patheffects.withStroke(linewidth=2.5, foreground='white')]
    for text, (x, y), key in [('SR', (1.0, 1.05), 'SR'), ('AR', (2.4, 2.4), 'AR'),
                              ('AI', (4.85, 3.0), 'AI'),
                              ('SI\nfast', (6.9, 3.3), 'SI_fast')]:
        ax.text(x, y, text, ha='center', va='center',
                color=REGION_COLORS[key][0], fontsize=FONTSIZE,
                fontweight='bold', path_effects=outline, linespacing=1.0)
    # the slow-oscillation strip is thin: label it from below
    ax.annotate('SI slow', xy=(7.0, 0.95), xytext=(6.6, 0.42),
                ha='center', va='center', color=REGION_COLORS['SI_slow'][0],
                fontsize=FONTSIZE - 1, fontweight='bold', path_effects=outline,
                arrowprops=dict(arrowstyle='-', color='C3', lw=0.8,
                                shrinkA=0, shrinkB=0))
    ax.text(0.15, 4.15, '$D$ = 2 ms', fontsize=FONTSIZE - 1, va='top',
            path_effects=outline)
    ax.set_xlim(0, 8)
    ax.set_ylim(0, top)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel(r'relative inhibition $g$')
    ax.set_ylabel(r'external drive $\eta = \nu_{ext} / \nu_{thr}$')
    style(ax)


if __name__ == '__main__':
    fig = plt.figure(figsize=(7.0, 2.7))
    grid = fig.add_gridspec(2, 3, width_ratios=[1.5, 0.8, 0.95], wspace=0.35,
                            hspace=0.6)
    ax_net = fig.add_subplot(grid[:, 0])
    ax_e = fig.add_subplot(grid[0, 1])
    ax_i = fig.add_subplot(grid[1, 1], sharex=ax_e)
    ax_grid = fig.add_subplot(grid[:, 2])

    network_panel(ax_net, np.random.default_rng(3))
    psp_panel(ax_e, ax_i)
    grid_panel(ax_grid)
    fig.canvas.draw()                         # positions after the layout
    panel_labels(fig, [(ax_net, 'A'), (ax_e, 'B'), (ax_grid, 'C')])

    for ext in ('pdf', 'png'):
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, f'Fig2_brunel_network.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"saved {path}")
