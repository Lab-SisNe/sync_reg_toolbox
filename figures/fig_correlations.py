# Figure: pairwise correlations in the four anchor regimes (REGIMES of
# network/run_brunel.py, all with D = 2 ms), as a function of the time
# scale over which spikes are compared:
#   A  mean binned Pearson correlation coefficient, bins of width Delta t
#   B  mean spike-time tiling coefficient STTC, coincidence window Delta
#   C  shift-normalized van Rossum distance d_vR / d_shift, time constant
#      tau_vR: mean over pairs (line) and interquartile range (band).
#      d_shift is the mean d_vR after shifting one train of the pair
#      circularly by N_SHIFTS random intervals in [MIN_SHIFT, T - MIN_SHIFT]
#      (measures/van_rossum.py); 1 = no more aligned than chance. An inset
#      shows the mean curves, without the bands, on a narrower y axis
#      (INSETS).
# over N_PAIRS random pairs of excitatory neurons, drawn with SEED, from
# the spikes after T_START (the same pairs in B and C). Spike times lie on
# the simulation grid, so all are computed in whole steps (dt).
#
# For SR, the pairs of C are also split into pairs of the same group and
# of different groups of the two antiphase groups (sr_groups), printed and
# plotted in a separate figure, Fig_correlations_SR_groups (not part of
# Fig_correlations).
#
# Run from the repository root:
#   python figures/fig_correlations.py
# Writes figures/output/Fig_correlations.svg and .pdf, and
# figures/output/Fig_correlations_SR_groups.svg and .pdf.

import matplotlib.pyplot as plt
import numpy as np

from helpers.trains import active_trains
from measures.STTC import sttc_pairs
from measures.pearson import pearson_pairs
from measures.van_rossum import grid_filtered, van_rossum_shift_pairs
from settings import (COLORS, DELTA_SWEEP, N_PAIRS, ORDER, SEED, T_START,
                      panel_labels, save, simulate, style)

TAU_SWEEP = DELTA_SWEEP[DELTA_SWEEP > 0]   # tau_vR (s); d_vR needs tau > 0
N_SHIFTS = 10                              # shifts per pair for d_shift
MIN_SHIFT = 50e-3                          # shifts in [50 ms, T - 50 ms]
SR = 'SR'                                  # regime with two antiphase groups
GROUP_TAU = 1e-3        # traces (filtered at GROUP_TAU, sampled every
GROUP_EVERY = 5         # GROUP_EVERY steps) correlated to find the groups

# Inset of panel C: the mean curves (no bands) on a narrower y axis. box
# is (x0, y0, width, height) in axes fractions, below the curves; ylim
# None takes the range of the curves, padded.
INSETS = {'vr': dict(box=(0.42, 0.06, 0.56, 0.48), ylim=None)}
INSET_FONTSIZE = 6


def sr_groups(trains, pairs, t_end, dt):
    """Same-group mask of the pairs of the two antiphase groups of SR.
    The neurons of the pairs are split by the sign of their entry in the
    leading eigenvector of the correlation matrix of their filtered traces
    (within-group correlations positive, across-group negative). If that
    eigenvector puts fewer than 10% of the neurons on one side (a common
    mode), the second one is used. Returns the mask and the mean
    correlation within and across groups as a check of the split."""
    neurons = np.unique(pairs)
    traces = np.array([grid_filtered(trains[i], GROUP_TAU, T_START, t_end,
                                     dt)[::GROUP_EVERY] for i in neurons],
                      dtype=np.float32)
    corr = np.corrcoef(traces)
    _, vectors = np.linalg.eigh(corr)
    for v in (vectors[:, -1], vectors[:, -2]):
        side = v > 0
        if 0.1 <= side.mean() <= 0.9:
            break
    same_side = side[:, None] == side[None, :]
    off_diag = ~np.eye(len(neurons), dtype=bool)
    group = dict(zip(neurons, side))
    same = np.array([group[a] == group[b] for a, b in pairs])
    return same, dict(fraction=side.mean(),
                      within=corr[same_side & off_diag].mean(),
                      across=corr[~same_side].mean())


def curves(name):
    """Mean Pearson rho and STTC over the pairs at every Delta in
    DELTA_SWEEP, and d_vR / d_shift of every pair at every tau in
    TAU_SWEEP (with the same-group mask for SR)."""
    data = simulate(name)
    trains, dt, t_end = data['trains_E'], data['dt'], data['t_end']
    rho = [np.nanmean(pearson_pairs(trains, delta, T_START, t_end, N_PAIRS,
                                    SEED, dt)) for delta in DELTA_SWEEP]
    sttc = [np.nanmean(sttc_pairs(trains, delta, T_START, t_end, N_PAIRS,
                                  SEED, dt)) for delta in DELTA_SWEEP]
    vr = van_rossum_shift_pairs(trains, TAU_SWEEP, T_START, t_end, dt,
                                N_PAIRS, SEED, N_SHIFTS, MIN_SHIFT)
    ratio = vr['d'] / vr['d_shift']
    vr_mean = np.nanmean(ratio, axis=0)
    print(f'{name}: rho {rho[0]:.2f} .. {rho[-1]:.2f}, '
          f'STTC {sttc[0]:.2f} .. {sttc[-1]:.2f}, '
          f'd_vR/d_shift {vr_mean[0]:.2f} .. {vr_mean[-1]:.2f}', flush=True)
    out = dict(rho=np.array(rho), sttc=np.array(sttc), vr=ratio)
    if name == SR and len(vr['pairs']):
        out['same'], info = sr_groups(active_trains(trains, T_START, t_end,
                                                    dt), vr['pairs'], t_end, dt)
        print(f'{name} groups: {info["fraction"]:.2f} of the neurons in one '
              f'group; mean correlation of traces (tau = '
              f'{GROUP_TAU * 1e3:g} ms) within {info["within"]:.2f}, across '
              f'{info["across"]:.2f}; {out["same"].sum()} same-group and '
              f'{(~out["same"]).sum()} different-group pairs', flush=True)
    return out


def band(ax, x, ratio, color, **kwargs):
    """Mean over pairs (line) and interquartile range (band) of ratio
    (pairs x tau)."""
    q25, q75 = np.nanpercentile(ratio, [25, 75], axis=0)
    ax.fill_between(x, q25, q75, color=color, alpha=0.2, lw=0, clip_on=False)
    return ax.plot(x, np.nanmean(ratio, axis=0), color=color, clip_on=False,
                   **kwargs)


def vr_ylim(ratios):
    """0 to the top of the interquartile ranges, rounded up to 0.1, at least
    1.2 so that the line at 1 is clear of the top."""
    top = max(np.nanmax(np.nanpercentile(r, 75, axis=0)) for r in ratios)
    return 0, max(1.2, np.ceil(10 * top) / 10)


def inset(ax, x, curves, box, ylim, ref=0, bands=None):
    """The curves {name: y} of the panel ax again, with their bands
    {name: (lower, upper)} if given, in an inset at box with the y limits
    ylim (None: the range of the curves and bands, padded by 10%) and a
    light line at y = ref."""
    if ylim is None:
        ys = list(curves.values()) + [b for pair in (bands or {}).values()
                                      for b in pair]
        lo = min(np.nanmin(y) for y in ys)
        hi = max(np.nanmax(y) for y in ys)
        pad = 0.1 * (hi - lo) or 0.05
        ylim = (lo - pad, hi + pad)
    ins = ax.inset_axes(box)
    for name in ORDER:
        if bands:
            ins.fill_between(x, *bands[name], color=COLORS[name], alpha=0.2,
                             lw=0)
        ins.plot(x, curves[name], color=COLORS[name], lw=0.8)
    ins.axhline(ref, color='0.7', lw=0.5, zorder=0)
    ins.set_xlim(0, x[-1])
    ins.set_xticks([0, 10, 20])
    ins.set_xticklabels([])
    ins.set_ylim(*ylim)
    ins.yaxis.set_major_locator(plt.MaxNLocator(2, steps=[1, 2, 5, 10]))
    style(ins)
    ins.tick_params(labelsize=INSET_FONTSIZE, length=2, pad=1)
    return ins


def plot(data):
    fig, axes = plt.subplots(1, 3, figsize=(6.0, 1.4))
    delta_ms = DELTA_SWEEP * 1e3
    for ax, key, xlabel, ylabel, ylim in (
            (axes[0], 'rho', r'Bin width $\Delta t$ (ms)',
             r'$\overline{\rho}$', (0, 1)),
            (axes[1], 'sttc', r'Coincidence window $\Delta$ (ms)',
             r'$\overline{\mathrm{STTC}}$', (-1, 1))):
        for name in ORDER:
            ax.plot(delta_ms, data[name][key], color=COLORS[name], label=name,
                    clip_on=False)
        ax.set_ylim(*ylim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    ax = axes[2]
    ax.axhline(1, color='0.5', lw=0.8, ls='--', zorder=0)
    for name in ORDER:
        band(ax, TAU_SWEEP * 1e3, data[name]['vr'], COLORS[name])
    ax.set_ylim(*vr_ylim([data[name]['vr'] for name in ORDER]))
    vr = {name: data[name]['vr'] for name in ORDER}
    inset(ax, TAU_SWEEP * 1e3, {n: np.nanmean(r, axis=0) for n, r in vr.items()},
          ref=1, **INSETS['vr'])
    ax.set_xlabel(r'Time constant $\tau_\mathrm{vR}$ (ms)')
    ax.set_ylabel(r'$d_\mathrm{vR}\,/\,d_\mathrm{vR}^\mathrm{shift}$')

    for ax in axes:
        ax.set_xlim(0, delta_ms[-1])
        ax.set_xticks([0, 10, 20])
        style(ax)
    fig.tight_layout(w_pad=2.0)
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=4, frameon=False,
               loc='lower center', bbox_to_anchor=(0.5, 1.0))
    panel_labels(fig, axes, 'ABC', same_height=True)
    return fig


def plot_sr_groups(sr):
    """d_vR / d_shift of SR for all pairs, same-group pairs and
    different-group pairs (mean and interquartile range), and a table."""
    tau_ms = TAU_SWEEP * 1e3
    same, ratio = sr['same'], sr['vr']
    parts = (('all pairs', ratio, '0.4', '-'),
             ('same group', ratio[same], COLORS[SR], '-'),
             ('different groups', ratio[~same], COLORS[SR], ':'))

    print(f'\n{SR}: d_vR / d_shift, mean [25%, 75%] over pairs')
    print(f'{"tau (ms)":>9}' + ''.join(f'{p[0]:>26}' for p in parts))
    for t in np.unique(np.searchsorted(tau_ms, [0.1, 0.5, 1, 2, 5, 10, 20])
                       .clip(0, len(tau_ms) - 1)):
        row = ''
        for _, r, _, _ in parts:
            q25, q75 = np.nanpercentile(r[:, t], [25, 75])
            row += f'{np.nanmean(r[:, t]):>12.2f} [{q25:.2f}, {q75:.2f}]'
        print(f'{tau_ms[t]:>9.2g}' + row)

    fig, ax = plt.subplots(figsize=(3.6, 1.6))
    ax.axhline(1, color='0.5', lw=0.8, ls='--', zorder=0)
    for label, r, color, ls in parts:
        band(ax, tau_ms, r, color, ls=ls, label=f'{label} ({len(r)})')
    ax.set_xlim(0, tau_ms[-1])
    ax.set_xticks([0, 10, 20])
    ax.set_ylim(*vr_ylim([r for _, r, _, _ in parts]))
    ax.set_xlabel(r'Time constant $\tau_\mathrm{vR}$ (ms)')
    ax.set_ylabel(r'$d_\mathrm{vR}\,/\,d_\mathrm{vR}^\mathrm{shift}$')
    ax.set_title(SR, fontsize='medium')
    ax.legend(frameon=False, fontsize='small', loc='upper left',
              bbox_to_anchor=(1.02, 1.0))
    style(ax)
    fig.subplots_adjust(left=0.14, right=0.62, bottom=0.27, top=0.86)
    return fig


if __name__ == '__main__':
    data = {name: curves(name) for name in ORDER}
    save(plot(data), 'Fig_correlations')
    if 'same' in data.get(SR, {}):
        save(plot_sr_groups(data[SR]), 'Fig_correlations_SR_groups')
