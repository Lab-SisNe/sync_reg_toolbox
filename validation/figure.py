"""
The validation figure (Fig. 4a of the chapter).

A  raster of every case (20 neurons, 200 ms)
B  the validation matrix: one row per measure, one column per case. Each
   cell shows our value (bold) and the analytical expectation below it; the
   fill says whether they agree (green), disagree (red, also marked with
   an x) or there is no closed form (grey). A cell where our output and the
   reference output differ is marked "≠ ref" (or "≈ ref" for a documented
   convention). The left column names the reference implementation and the
   largest relative difference to it over all cases; the right column says
   whether the measure tells the regimes apart (SR, AR, SI, AI cases).
C  PSD of the population rate: independent Poisson and rhythmic cases,
   ours (lines) and Elephant (dots), against the shot-noise floor 2 nu / N
D  phase of the spikes relative to the rate of the other half of the
   population, against the density expected from the 140 Hz rhythm
E  coherence between the rates of the two halves, ours and Elephant,
   against the bias 1/K_eff of unrelated signals
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from cases import DEPTH, F0, N, NU
from comparisons import (BIN_RATE, N_SINGLE, PLV_BAND, as_monitor,
                         coherence_check, psd_welch, signals)
from expected import welch_segments
from expected import spike_plv as expected_spike_plv
from measures.PLV import instantaneous_phase, spike_phases

FONT = 7
FILL = {'agrees': '#cfe8d6', 'disagrees': '#f4c7c3', 'none': '#efefef',
        'match': '#cfe8d6', 'convention': '#fbe7b5', 'differs': '#f4c7c3'}
INK, MUTED, RED, AMBER = '#1a1a1a', '#555555', '#b3261e', '#8a6100'
GREY, RHYTHM = '0.45', 'C3'

# layout, in inches
WIDTH = 8.5
LABEL_W, REF_W, CASE_W, REG_W = 2.0, 1.3, 0.68, 0.4
LEGEND_H = 0.55
ROW_H, GROUP_H, HEAD_H = 0.33, 0.22, 0.32
RASTER_H, BOTTOM_H = 0.7, 1.45


def fmt(v):
    if v is None or not np.isfinite(v):
        return '–'
    a = abs(v)
    if a >= 100:
        return f'{v:.0f}'
    if a >= 10:
        return f'{v:.1f}'
    if a >= 1:
        return f'{v:.2f}'
    return f'{v:.3f}'.replace('-0.000', '0.000')


def style(ax):
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(labelsize=FONT, length=2.5, width=0.6)
    for spine in ('left', 'bottom'):
        ax.spines[spine].set_linewidth(0.6)
    ax.xaxis.label.set_size(FONT)
    ax.yaxis.label.set_size(FONT)


def panel_letter(fig, x, y, letter):
    fig.text(x, y, letter, fontsize=11, weight='bold', va='bottom')


def make_figure(cases, cells, separated, path):
    checks = []
    for cell in cells:
        if cell.check not in checks:
            checks.append(cell.check)
    groups = []
    for check in checks:
        if check.group not in groups:
            groups.append(check.group)
    n_cases = len(cases)
    matrix_w = REF_W + n_cases * CASE_W + REG_W
    matrix_h = HEAD_H + len(checks) * ROW_H + len(groups) * GROUP_H
    top = 0.15 + 0.38 + RASTER_H + 0.32 + 0.12
    height = top + matrix_h + LEGEND_H + 0.55 + BOTTOM_H + 0.42
    fig = plt.figure(figsize=(WIDTH, height))

    def axes(left, bottom, width, h):            # inches from bottom-left
        return fig.add_axes([left / WIDTH, bottom / height, width / WIDTH,
                             h / height])

    # --- A: rasters, one above each case column -----------------------------
    raster_bottom = height - 0.15 - 0.38 - RASTER_H
    for k, case in enumerate(cases):
        left = LABEL_W + REF_W + k * CASE_W + 0.07
        ax = axes(left, raster_bottom, CASE_W - 0.14, RASTER_H)
        for n in range(20):
            s = case.trains[n]
            s = s[(s >= 1.0) & (s < 1.2)]
            ax.vlines((s - 1.0) * 1e3, n + 0.6, n + 1.4, lw=0.5, color=INK)
        ax.set_xlim(0, 200)
        ax.set_ylim(0.5, 20.5)
        ax.set_xticks([0, 200])
        ax.set_yticks([1, 20] if k == 0 else [])
        title = case.title + (f"\n[{case.regime}]" if case.regime else '')
        ax.set_title(title, fontsize=FONT - 1, pad=3, linespacing=1.1)
        style(ax)
        ax.tick_params(labelsize=FONT - 1)
        if k == 0:
            ax.set_ylabel('neuron', fontsize=FONT - 1, labelpad=1)
        ax.set_xlabel('ms', fontsize=FONT - 1, labelpad=0)
    panel_letter(fig, 0.02, (raster_bottom + RASTER_H + 0.2) / height, 'A')

    # --- B: the matrix ------------------------------------------------------
    matrix_bottom = height - top - matrix_h
    ax = axes(LABEL_W, matrix_bottom, matrix_w, matrix_h)
    ax.set_xlim(0, matrix_w)
    ax.set_ylim(matrix_h, 0)
    ax.axis('off')
    panel_letter(fig, 0.02, (matrix_bottom + matrix_h) / height, 'B')

    def box(x, y, w, h, color):
        ax.add_patch(Rectangle((x + 0.02, y + 0.02), w - 0.04, h - 0.04,
                               facecolor=color, edgecolor='none'))

    def case_x(k):
        return REF_W + k * CASE_W

    ax.text(REF_W / 2, HEAD_H / 2, 'Reference\n(max rel. difference)',
            ha='center', va='center', fontsize=FONT - 1, color=MUTED,
            linespacing=1.0)
    ax.text(case_x(n_cases) + REG_W / 2, HEAD_H / 2, 'Tells\nregimes\napart',
            ha='center', va='center', fontsize=FONT - 1.5, color=MUTED,
            linespacing=0.95)
    for k, case in enumerate(cases):
        ax.text(case_x(k) + CASE_W / 2, HEAD_H / 2, case.column,
                ha='center', va='center', fontsize=FONT + 1, weight='bold')

    y = HEAD_H
    for group in groups:
        ax.text(-LABEL_W + 0.05, y + GROUP_H / 2 + 0.02, group,
                ha='left', va='center', fontsize=FONT, weight='bold',
                style='italic')
        ax.plot([-LABEL_W + 0.05, matrix_w], [y + 0.01, y + 0.01], color=INK,
                lw=0.6, clip_on=False)
        y += GROUP_H
        for check in [c for c in checks if c.group == group]:
            mine = [c for c in cells if c.check is check]
            ax.text(-0.06, y + ROW_H / 2, check.label, ha='right',
                    va='center', fontsize=FONT)
            # reference column
            statuses = [c.reference_status for c in mine]
            worst = max((c.difference for c in mine
                         if c.reference_status != 'n/a'), default=np.nan)
            status = ('differs' if 'differs' in statuses else
                      'convention' if 'convention' in statuses else 'match')
            box(0, y, REF_W, ROW_H, FILL[status])
            mark = {'match': '=', 'convention': '≈', 'differs': '≠'}[status]
            ax.text(REF_W / 2, y + ROW_H * 0.32, check.reference,
                    ha='center', va='center', fontsize=FONT - 2.3, color=INK)
            ax.text(REF_W / 2, y + ROW_H * 0.72,
                    f"{mark} {worst:.0e}" if np.isfinite(worst) else mark,
                    ha='center', va='center', fontsize=FONT - 1,
                    color={'match': INK, 'convention': AMBER,
                           'differs': RED}[status], weight='bold')
            # one cell per case
            for k, case in enumerate(cases):
                cell = next(c for c in mine if c.case is case)
                x = case_x(k)
                box(x, y, CASE_W, ROW_H, FILL[cell.theory_status])
                value = fmt(cell.value)
                if cell.theory_status == 'disagrees':
                    value = '✗ ' + value
                ax.text(x + CASE_W / 2, y + ROW_H * 0.36, value, ha='center',
                        va='center', fontsize=FONT, weight='bold', color=INK)
                if cell.expect is None:
                    note = ('no peak expected' if check.key == 'f_peak'
                            else 'no closed form')
                elif not np.isfinite(cell.expect.value):
                    note = 'exp. no rhythm'
                elif cell.expect.harmonic:
                    note = 'exp. k × ' + fmt(cell.expect.value)
                else:
                    note = 'exp. ' + fmt(cell.expect.value)
                ax.text(x + CASE_W / 2, y + ROW_H * 0.75, note, ha='center',
                        va='center', fontsize=FONT - 2, color=MUTED)
                if cell.reference_status in ('differs', 'convention'):
                    differs = cell.reference_status == 'differs'
                    ax.text(x + CASE_W - 0.05, y + 0.04,
                            '≠' if differs else '≈', ha='right', va='top',
                            fontsize=FONT, weight='bold',
                            color=RED if differs else AMBER)
            # regimes column
            sep = separated[check.key]
            x = case_x(n_cases)
            box(x, y, REG_W, ROW_H, {True: FILL['agrees'], False:
                                     FILL['disagrees'], None: FILL['none']}[sep])
            ax.text(x + REG_W / 2, y + ROW_H / 2,
                    {True: '✓', False: '✗', None: '–'}[sep], ha='center',
                    va='center', fontsize=FONT + 1, color=INK)
            y += ROW_H

    ax.text(-LABEL_W + 0.05, y + 0.12,
            'Cells: our value (bold) and the analytical expectation. Green: '
            'agrees within the tolerance fixed in expected.py; red with ✗: '
            'disagrees; grey: no closed form.\n'
            '≠ in a cell: our output differs from the reference on that case; '
            '≈: differs only by a documented convention (README.md).\n'
            'Reference column: st., corr., dis., spec., ph. are Elephant '
            'modules (Table 1.4); = identical to 1e-9, ≈ convention, ≠ '
            'differs; number: largest relative difference over the cases.',
            ha='left', va='top', fontsize=FONT - 1.5, color=MUTED,
            linespacing=1.35)

    # --- C, D, E: spectra, phases, coherence --------------------------------
    by_key = {case.key: case for case in cases}
    bottom = 0.42
    panel_w, gap = 2.05, 0.75
    lefts = [0.55, 0.55 + panel_w + gap, 0.55 + 2 * (panel_w + gap)]
    shown = (('poisson', GREY, 'A  independent Poisson'),
             ('rhythmic', RHYTHM, 'E  rhythmic (140 Hz)'))

    ax = axes(lefts[0], bottom, panel_w, BOTTOM_H)
    for key, color, label in shown:
        ours, ref = psd_welch(by_key[key])
        f = np.arange(len(ours)) / (BIN_RATE * 2 * (len(ours) - 1))
        ax.semilogy(f[1:], ours[1:], color=color, lw=0.7, label=label)
        ax.semilogy(f[1::6], ref[1::6], '.', color=INK, ms=1.2)
    ax.semilogy([], [], '.', color=INK, ms=3, label='Elephant (every 6th bin)')
    ax.axhline(2 * NU / N, color=INK, ls='--', lw=0.7,
               label=r'$2\nu/N$ (shot noise)')
    ax.set_xlim(0, 500)
    ax.set_ylim(3e-2, 3e3)
    ax.set_xlabel('frequency (Hz)')
    ax.set_ylabel('PSD of rate (Hz$^2$/Hz)')
    ax.legend(fontsize=FONT - 2, frameon=False, loc='upper right')
    style(ax)
    panel_letter(fig, (lefts[0] - 0.5) / WIDTH, (bottom + BOTTOM_H + 0.1)
                 / height, 'C')

    ax = axes(lefts[1], bottom, panel_w, BOTTOM_H)
    bins = np.linspace(-np.pi, np.pi, 37)
    for key, color, label in shown:
        case = by_key[key]
        _, _, other_half = signals(case)
        phase = instantaneous_phase(other_half, 1 / BIN_RATE, PLV_BAND)
        phases = np.concatenate([spike_phases(t, phase, BIN_RATE)
                                 for t in case.trains[:N_SINGLE]])
        ax.hist(phases, bins=bins, density=True, histtype='step', color=color,
                lw=0.9, label=label)
    plv = expected_spike_plv(by_key['rhythmic'])['rhythmic'].value
    phi = np.linspace(-np.pi, np.pi, 200)
    ax.plot(phi, (1 + 2 * plv * np.cos(phi)) / (2 * np.pi), '--', color=INK,
            lw=0.7, label=rf'$(1 + 2R\cos\phi)/2\pi$, $R$ = {plv:.3f}')
    ax.set_xlim(-np.pi, np.pi)
    ax.set_xticks([-np.pi, 0, np.pi], [r'$-\pi$', '0', r'$\pi$'])
    ax.set_ylim(0, 0.42)
    ax.set_xlabel('spike phase (rate of other half)')
    ax.set_ylabel('density')
    ax.legend(fontsize=FONT - 2, frameon=False, loc='upper left')
    style(ax)
    panel_letter(fig, (lefts[1] - 0.5) / WIDTH, (bottom + BOTTOM_H + 0.1)
                 / height, 'D')

    ax = axes(lefts[2], bottom, panel_w, BOTTOM_H)
    for key, color, label in shown:
        ours, ref = coherence_check(by_key[key])
        f = np.arange(len(ours)) / (BIN_RATE * 2 * (len(ours) - 1))
        ax.plot(f, ours, color=color, lw=0.6, label=label)
        ax.plot(f[::6], ref[::6], '.', color=INK, ms=1.2)
    _, K_eff = welch_segments()
    ax.axhline(1 / K_eff, color=INK, ls='--', lw=0.7,
               label=rf'bias $1/K_\mathrm{{eff}}$ = {1 / K_eff:.3f}')
    ax.set_xlim(0, 500)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('frequency (Hz)')
    ax.set_ylabel('coherence of halves')
    ax.legend(fontsize=FONT - 2, frameon=False, loc='upper right')
    style(ax)
    panel_letter(fig, (lefts[2] - 0.5) / WIDTH, (bottom + BOTTOM_H + 0.1)
                 / height, 'E')

    fig.savefig(path + '.pdf')
    fig.savefig(path + '.png', dpi=200)
    plt.close(fig)
