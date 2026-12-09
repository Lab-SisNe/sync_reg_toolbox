"""
The validation figures.

validation_matrix: one row per measure, one column per case. On top, the
    name of each case and a raster of 20 of its neurons (200 ms, from
    t = 1 s). Below, each cell shows the toolbox value (bold), the same
    number from the reference implementation (ref) and the analytical value
    (theory). The left column names the reference implementation.

validation_matrix_simplified: the same matrix without the rows listed in
    NOT_IN_SIMPLIFIED.

validation_curves: the full curves behind three rows of the matrix, for
    the independent Poisson and the rhythmic (140 Hz) cases.
    A  PSD of the population rate, sync_reg (lines) and Matplotlib (dots),
       against the shot-noise floor 2 nu / N
    B  phase of the spikes relative to the rate of the other half of the
       population, against the density expected from the 140 Hz rhythm
    C  coherence between the rates of the two halves, sync_reg (lines) and
       Matplotlib (dots), against the bias 1/K_eff of unrelated signals
"""

import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from cases import F0, N, NU
from comparisons import (BIN_RATE, N_SINGLE, PLV_BAND, coherence_check,
                         psd_welch, signals)
from expected import AnyMultiple, welch_segments
from expected import spike_plv as expected_spike_plv
from sync_reg_toolbox.measures.PLV import instantaneous_phase, phase_at_spikes

FONT = 7
CELL = '#f2f2f2'
INK, MUTED = '#1a1a1a', '#555555'
GREY, RHYTHM = '0.45', 'C3'

# layout of the matrix figure, in inches, drawn at the text width of the
# chapter so that the font sizes below are the printed ones
WIDTH = 4.8
LABEL_W, REF_W, CASE_W = 1.0, 0.72, 0.616
MARGIN = 0.12                         # above and below the matrix
CURVES_WIDTH = 4.8                    # the curves figure, at the text width
HEAD_H = 0.42                         # case letter and name
RASTER_H, RASTER_ROW_H = 0.55, 0.8    # raster axes, and its row with ticks
RASTER_GAP = 0.06                     # between neighbouring rasters
ROW_H, GROUP_H = 0.34, 0.22
# font sizes of the matrix (pt): measure names, values, ref and theory
# lines, reference implementations
LABEL_FONT, VALUE_FONT, SUB_FONT, REF_FONT = 6.5, 6.5, 5.2, 5.0

# rows of the matrix left out of the simplified version (keys of CHECKS)
NOT_IN_SIMPLIFIED = ('rate', 'isi_hist', 'cv_isi', 'fano', 'ccg', 'vp', 'vr',
                     'isi_distance', 'spike_distance', 'kernel_rate',
                     'kuramoto', 'chi_signals', 'ppc_pairs', 'psd_multitaper',
                     'f_peak', 'spike_plv', 'lfp_phenomenological',
                     'lfp_synaptic', 'lfp_rate', 'autocov', 'continuous_plv',
                     'aperiodic', 'prominence')


def fmt(v):
    if v is None or not np.isfinite(v):
        return '–'
    a = abs(v)
    if a >= 1e4:
        return f'{v:.1e}'
    if a >= 100:
        return f'{v:.0f}'
    if a >= 10:
        return f'{v:.1f}'
    if a >= 1:
        return f'{v:.2f}'
    return f'{v:.3f}'.replace('-0.000', '0.000')


def theory_text(e):
    if e is None:
        return 'theory –'
    if isinstance(e, AnyMultiple):
        return 'theory k × ' + fmt(e.of)
    if np.isnan(e):
        return 'theory no rhythm'
    return 'theory ' + fmt(e)


def shown_length(text):
    """Approximate number of characters text takes once drawn: a mathtext
    command counts as one, and $ { } ^ as none."""
    return len(re.sub(r'[${}^]', '', re.sub(r'\\[A-Za-z]+', 'x', text)))


def wrap(text, width, breaks=' '):
    """text on one line, or on two if it is longer than about width
    characters, split after one of the characters in breaks (never inside
    $...$, mathtext): before ' (' if both lines fit, otherwise where the
    longer line is shortest, at a space if that fits."""
    if shown_length(text) <= width:
        return text
    cuts, in_math = [], False
    for i, ch in enumerate(text):
        if ch == '$':
            in_math = not in_math
        elif ch in breaks and not in_math:
            cuts.append(i)

    def lines(i):
        return text[:i + 1].rstrip(), text[i + 1:]

    def longest(i):
        return max(shown_length(line) for line in lines(i))

    paren = [i for i in cuts if text[i] == ' ' and text[i + 1:i + 2] == '(']
    spaces = [i for i in cuts if text[i] == ' ']
    for group in (paren[:1], spaces, cuts):
        if group:
            i = min(group, key=longest)
            if longest(i) <= width or group is cuts:
                return '\n'.join(lines(i))
    return text


def style(ax):
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(labelsize=FONT, length=2.5, width=0.6)
    for spine in ('left', 'bottom'):
        ax.spines[spine].set_linewidth(0.6)
    ax.xaxis.label.set_size(FONT)
    ax.yaxis.label.set_size(FONT)


def save(fig, path):
    fig.savefig(path + '.pdf')
    fig.savefig(path + '.png', dpi=200)
    plt.close(fig)


# =============================================================================
# The validation matrix
# =============================================================================

def make_matrix_figure(cases, cells, path, leave_out=()):
    """The matrix of cells, without the rows whose key is in leave_out."""
    checks = []
    for cell in cells:
        if cell.check not in checks and cell.check.key not in leave_out:
            checks.append(cell.check)
    groups = []
    for check in checks:
        if check.group not in groups:
            groups.append(check.group)
    n_cases = len(cases)
    matrix_w = REF_W + n_cases * CASE_W
    matrix_h = (HEAD_H + RASTER_ROW_H + len(checks) * ROW_H
                + len(groups) * GROUP_H)
    height = matrix_h + 2 * MARGIN
    fig = plt.figure(figsize=(WIDTH, height))

    # one axes for the whole table, in inches, y pointing down
    ax = fig.add_axes([LABEL_W / WIDTH, MARGIN / height, matrix_w / WIDTH,
                       matrix_h / height])
    ax.set_xlim(0, matrix_w)
    ax.set_ylim(matrix_h, 0)
    ax.axis('off')

    def case_x(k):
        return REF_W + k * CASE_W

    def box(x, y, w, h):
        ax.add_patch(Rectangle((x + 0.02, y + 0.02), w - 0.04, h - 0.04,
                               facecolor=CELL, edgecolor='none'))

    # --- column names ------------------------------------------------------
    ax.text(REF_W / 2, HEAD_H * 0.5, 'Reference', ha='center', va='center',
            fontsize=SUB_FONT, color=MUTED)
    for k, case in enumerate(cases):
        x = case_x(k) + CASE_W / 2
        ax.text(x, HEAD_H * 0.15, case.column, ha='center', va='center',
                fontsize=VALUE_FONT + 1.5, weight='bold')
        ax.text(x, HEAD_H * 0.33, case.title, ha='center', va='top',
                fontsize=SUB_FONT, linespacing=1.1)

    # --- rasters, below the column names -------------------------------------
    raster_top = HEAD_H + 0.05                    # in table coordinates
    ax.text(-0.06, raster_top + RASTER_H / 2, 'Raster\n(20 neurons)',
            ha='right', va='center', fontsize=LABEL_FONT, linespacing=1.1)
    for k, case in enumerate(cases):
        left = LABEL_W + case_x(k) + RASTER_GAP / 2
        bottom = MARGIN + matrix_h - raster_top - RASTER_H
        raster = fig.add_axes([left / WIDTH, bottom / height,
                               (CASE_W - RASTER_GAP) / WIDTH, RASTER_H / height])
        for n in range(20):
            s = case.trains[n]
            s = s[(s >= 1.0) & (s < 1.2)]
            raster.vlines((s - 1.0) * 1e3, n + 0.6, n + 1.4, lw=0.4,
                          color=INK)
        raster.set_xlim(0, 200)
        raster.set_ylim(0.5, 20.5)
        raster.set_xticks([0, 200], ['0', '200 ms'])
        raster.set_yticks([1, 20] if k == 0 else [])
        style(raster)
        raster.tick_params(labelsize=SUB_FONT, length=2, pad=1.5)
        # tick labels inside the ends of the axis, clear of the next raster
        first, last = raster.get_xticklabels()
        first.set_horizontalalignment('left')
        last.set_horizontalalignment('right')

    # --- one row per measure -------------------------------------------------
    y = HEAD_H + RASTER_ROW_H
    for group in groups:
        ax.text(-LABEL_W + 0.03, y + GROUP_H / 2 + 0.02, group,
                ha='left', va='center', fontsize=LABEL_FONT, weight='bold',
                style='italic')
        ax.plot([-LABEL_W + 0.03, matrix_w], [y + 0.01, y + 0.01], color=INK,
                lw=0.6, clip_on=False)
        y += GROUP_H
        for check in [c for c in checks if c.group == group]:
            mine = [c for c in cells if c.check is check]
            ax.text(-0.06, y + ROW_H / 2, wrap(check.label, 18), ha='right',
                    va='center', fontsize=LABEL_FONT, linespacing=1.1)
            # reference column: the reference implementation
            box(0, y, REF_W, ROW_H)
            ax.text(REF_W / 2, y + ROW_H / 2,
                    wrap(check.reference, 18, breaks=' ._'),
                    ha='center', va='center', fontsize=REF_FONT, color=INK,
                    linespacing=1.1)
            # one cell per case: sync_reg, reference, theory
            for k, case in enumerate(cases):
                cell = next(c for c in mine if c.case is case)
                x = case_x(k) + CASE_W / 2
                box(case_x(k), y, CASE_W, ROW_H)
                ax.text(x, y + ROW_H * 0.27, fmt(cell.value), ha='center',
                        va='center', fontsize=VALUE_FONT, weight='bold',
                        color=INK)
                ax.text(x, y + ROW_H * 0.55, 'ref ' + fmt(cell.reference_value),
                        ha='center', va='center', fontsize=SUB_FONT,
                        color=MUTED)
                ax.text(x, y + ROW_H * 0.79, theory_text(cell.expected),
                        ha='center', va='center', fontsize=SUB_FONT,
                        color=MUTED)
            y += ROW_H

    save(fig, path)


# =============================================================================
# The curves: PSD, spike phases, coherence
# =============================================================================

def dot_bins(f, start):
    """Bins where the reference is drawn: every 6th bin from start, plus
    the bin of the 140 Hz rhythm."""
    return np.union1d(np.arange(start, len(f), 6), [np.argmin(abs(f - F0))])


def make_curves_figure(cases, path):
    by_key = {case.key: case for case in cases}
    shown = (('poisson', GREY, 'independent Poisson'),
             ('rhythmic', RHYTHM, 'rhythmic (140 Hz)'))
    # A and B on top, C below A; the legend takes the fourth place
    fig, grid = plt.subplots(2, 2, figsize=(CURVES_WIDTH, 3.9))
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.1, top=0.94,
                        wspace=0.45, hspace=0.55)
    axes = [grid[0, 0], grid[0, 1], grid[1, 0]]
    legend_ax = grid[1, 1]
    legend_ax.axis('off')

    # --- A: PSD of the population rate ---------------------------------------
    ax = axes[0]
    for key, color, label in shown:
        sync_reg, ref = psd_welch(by_key[key])
        f = np.arange(len(sync_reg)) / (BIN_RATE * 2 * (len(sync_reg) - 1))
        ax.semilogy(f[1:], sync_reg[1:], color=color, lw=0.7, label=label)
        dots = dot_bins(f, 1)
        ax.semilogy(f[dots], ref[dots], '.', color=INK, ms=1.2)
    ax.axhline(2 * NU / N, color=INK, ls='--', lw=0.7)
    ax.set_xlim(0, 500)
    ax.set_ylim(3e-2, 3e3)
    ax.set_xlabel('frequency (Hz)')
    ax.set_ylabel('PSD of rate (Hz$^2$/Hz)')

    # --- B: phase of the spikes relative to the population rhythm ------------
    ax = axes[1]
    bins = np.linspace(-np.pi, np.pi, 37)
    for key, color, label in shown:
        case = by_key[key]
        _, _, other_half = signals(case)
        phase = instantaneous_phase(other_half, BIN_RATE, PLV_BAND)
        phases = np.concatenate([phase_at_spikes(t, phase, BIN_RATE)
                                 for t in case.trains[:N_SINGLE]])
        ax.hist(phases, bins=bins, density=True, histtype='step', color=color,
                lw=0.9)
    plv = expected_spike_plv(by_key['rhythmic'])['rhythmic']
    phi = np.linspace(-np.pi, np.pi, 200)
    ax.plot(phi, (1 + 2 * plv * np.cos(phi)) / (2 * np.pi), '--', color=INK,
            lw=0.7)
    ax.set_xlim(-np.pi, np.pi)
    ax.set_xticks([-np.pi, 0, np.pi], [r'$-\pi$', '0', r'$\pi$'])
    ax.set_ylim(0, 0.42)
    ax.set_xlabel('spike phase')
    ax.set_ylabel('density')

    # --- C: coherence between the two halves ---------------------------------
    ax = axes[2]
    for key, color, label in shown:
        sync_reg, ref = coherence_check(by_key[key])
        f = np.arange(len(sync_reg)) / (BIN_RATE * 2 * (len(sync_reg) - 1))
        ax.plot(f, sync_reg, color=color, lw=0.6)
        dots = dot_bins(f, 0)
        ax.plot(f[dots], ref[dots], '.', color=INK, ms=1.2)
    _, K_eff = welch_segments()
    ax.axhline(1 / K_eff, color=INK, ls='--', lw=0.7)
    ax.set_xlim(0, 500)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('frequency (Hz)')
    ax.set_ylabel('coherence of halves')

    # one legend for the three panels
    handles = [Line2D([], [], color=GREY, lw=0.9, label=shown[0][2]),
               Line2D([], [], color=RHYTHM, lw=0.9, label=shown[1][2]),
               Line2D([], [], color=INK, ls='--', lw=0.7, label='expected'),
               Line2D([], [], color=INK, ls='', marker='.', ms=3,
                      label='Matplotlib (A, C)')]
    legend_ax.legend(handles=handles, loc='center', frameon=False,
                     fontsize=FONT + 0.5, handlelength=2.0, labelspacing=0.9)

    for ax, letter in zip(axes, 'ABC'):
        style(ax)
        ax.text(-0.3, 1.04, letter, transform=ax.transAxes, fontsize=9,
                weight='bold', va='bottom')
    save(fig, path)
