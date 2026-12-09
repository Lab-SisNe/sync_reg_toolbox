# Figure: spike-to-population phase locking in the four reference simulations
# (REGIMES of sync_reg_toolbox/network/run_brunel.py, D = 2 ms), measured by
# the pairwise phase consistency PPC (Vinck et al. 2010,
# sync_reg_toolbox/measures/PPC.py).
#
# For every neuron i (E and I together), the phase of each of its spikes is
# the Hilbert phase of the population rate of the other neurons, r_{-i}(t),
# band-passed in f_peak +- 20% (PHASE_BAND) around the peak of the PSD of the
# rate r(t) (settings; 0 = peak of the filtered rate).
#
# (A) PSD of r(t); shaded: the band of each regime. SR is a control: its
#     rhythm, of period about D, is faster than the neurons fire (each fires
#     every other cycle, in one of two clusters), so a band at the
#     subharmonic would split the clusters and give a low PPC; at f_peak the
#     PPC is close to 1. AR has no rhythm: its f_peak is the top of a
#     broad bump of the PSD, and its PPC is close to 0.
# (B) Phase histogram of all the spikes of the network.
# (C) Distribution across neurons of PPC_i (0 without locking: the PPC has
#     no bias). Legend: median and, in parentheses, fraction of neurons
#     significantly locked, Rayleigh test at P_LOCK, with Rayleigh
#     Z = R^2/M = 1 + (M - 1) PPC. With many spikes (AR, SR) even a small
#     PPC is significant: the test says whether there is locking, PPC_i how
#     strong it is.
# (D) PPC_i against the ISI CV of the same neuron (grey: not significantly
#     locked): neurons can fire irregularly (CV close to 1) and still be
#     locked to the rhythm, and regularly (AR) without being locked.
# (E) Fraction of neurons significantly locked in the data and in two
#     surrogates where the spikes keep no relation to the rhythm, with the
#     same Rayleigh test: (i) every SURROGATE_SEGMENT of every train is
#     shifted circularly, within the segment, by its own random amount (one
#     shift of the whole train would only move the preferred phase of a
#     neuron locked to a steady rhythm); (ii) the phases of the spikes are
#     taken in the rate of an independent realization of the same regime
#     (seed INDEPENDENT_SEED: other synapses, initial potentials and
#     external input). A calibrated test gives P_LOCK (dashed). With a
#     steady rhythm and regular neurons (SR), the spikes of one segment or
#     of the whole run stay at a fixed phase of any rhythm of that period,
#     so neither surrogate can remove the locking there.
#
# Run from the repository root:
#   python figures/fig_ppc.py
# Writes figures/output/Fig_ppc.svg and .pdf.

import os

import matplotlib.pyplot as plt
import numpy as np
from brian2 import ms
from matplotlib.patches import Patch

from sync_reg_toolbox.helpers.signals import analytic_signal
from sync_reg_toolbox.helpers.time_grid import bins
from sync_reg_toolbox.helpers.trains import flatten
from sync_reg_toolbox.measures.ISI_CV import isi_cv_population
from sync_reg_toolbox.measures.PLV import spike_phases_population
from sync_reg_toolbox.measures.PPC import ppc_values
from sync_reg_toolbox.network.run_brunel import REGIMES
from settings import (COLORS, EDGE, FONTSIZE, NETWORK_SEED, ORDER, SEED,
                      SIMTIME, T_START, network_psd, panel_labels, phase_band,
                      save, simulate, style)

REGIMES_SHOWN = ORDER      # AR, AI, SI, SR
F_MAX = 600                # Hz, upper limit of panel A
P_LOCK = 0.05              # significance of the Rayleigh test
PHASE_BINS = np.linspace(-np.pi, np.pi, 37)
PPC_BINS = np.linspace(-0.2, 1.0, 61)
PHASE_TICKS = ([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi],
               ['$-\\pi$', '$-\\pi/2$', '0', '$\\pi/2$', '$\\pi$'])
SURROGATE_SEGMENT = 0.2    # s, pieces of a train shifted independently (E)
INDEPENDENT_SEED = NETWORK_SEED + 1     # realization of the control (E)
INDEPENDENT_DIR = os.path.join('data', 'reference', 'independent')
SURROGATES = {'data': 'Data',
              'shift': f'Segments of {SURROGATE_SEGMENT * 1e3:g} ms shifted',
              'independent': 'Rate of an independent run'}
HATCHES = {'data': None, 'shift': '//////', 'independent': '....'}


def rayleigh_p(ppc_i, M):
    """p-value of the Rayleigh test of uniformity of M spike phases, from
    their PPC: R^2 = M + M (M - 1) PPC, with Zar's (1999) correction."""
    M = np.asarray(M, dtype=float)
    R2 = M + M * (M - 1) * ppc_i
    with np.errstate(invalid='ignore'):
        return np.minimum(1, np.exp(np.sqrt(1 + 4 * M + 4 * (M ** 2 - R2))
                                    - (1 + 2 * M)))


def independent_run(name):
    """An independent realization of a reference simulation: the same g,
    eta, D and SIMTIME with seed INDEPENDENT_SEED, stored in
    INDEPENDENT_DIR/<name>.npz the first time and loaded afterwards."""
    from sync_reg_toolbox.network.grid import (
        ROOT, load_run, run_one, stored_matches)
    p = REGIMES[name]
    g, eta, D = p['g'], p['eta'], float(p['D'] / ms)
    path = os.path.join(ROOT, INDEPENDENT_DIR, f'{name}.npz')
    if not stored_matches(path, g, eta, D, SIMTIME, INDEPENDENT_SEED):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        line = run_one((g, eta, SIMTIME, D, INDEPENDENT_SEED, path))
        print(f'independent run of {name}: {line}', flush=True)
        if 'FAILED' in line:
            raise RuntimeError(f'independent run of {name}: {line}')
    return load_run(path)


def spike_samples(data):
    """Neuron index (E then I) and sample from T_START of every spike in
    [T_START, t_end), the number of samples and of neurons."""
    trains = data['trains_E'] + data['trains_I']
    dt = data['dt']
    k0 = int(round(T_START / dt))
    n_steps = int(round(data['t_end'] / dt)) - k0
    idx, t = flatten(trains)
    n = bins(t, 0.0, dt) - k0
    inside = (n >= 0) & (n < n_steps)
    return idx[inside], n[inside], n_steps, len(trains)


def population_signal(data, band):
    """Analytic signal of the spike counts of all the neurons of a run in
    bins of dt from T_START, band-passed in band (as in
    sync_reg_toolbox.measures.PLV.spike_phases_population)."""
    idx, n, n_steps, _ = spike_samples(data)
    counts = np.bincount(n, minlength=n_steps).astype(float)
    return analytic_signal(counts, data['dt'], band)


def locking(idx, theta, N):
    """PPC of every neuron and whether its phases are significantly
    non-uniform (Rayleigh test at P_LOCK)."""
    ppc_i = ppc_values(idx, theta, N)
    M = np.bincount(idx, minlength=N)
    return ppc_i, rayleigh_p(ppc_i, M) < P_LOCK


def surrogates(data, band):
    """{kind: (PPC of every neuron, locked)} of the two surrogates of
    panel E. shift: every SURROGATE_SEGMENT of every train shifted
    circularly within the segment by an independent random amount (SEED),
    phases in the rate of the run itself; independent: the spikes
    unchanged, phases in the rate of independent_run."""
    dt = data['dt']
    idx, n, n_steps, N = spike_samples(data)
    e = int(round(EDGE / dt))
    L = int(round(SURROGATE_SEGMENT / dt))
    start = (n // L) * L
    length = np.minimum(L, n_steps - start)
    rng = np.random.default_rng(SEED)
    offset = rng.integers(0, L, size=(N, -(-n_steps // L)))
    moved = start + (n - start + offset[idx, n // L]) % length
    z = population_signal(data, band)
    keep = (moved >= e) & (moved < n_steps - e)
    out = {'shift': locking(idx[keep], np.angle(z[moved[keep]]), N)}
    z = population_signal(independent_run(data['name']), band)
    keep = (n >= e) & (n < n_steps - e)
    out['independent'] = locking(idx[keep], np.angle(z[n[keep]]), N)
    return out


def spike_phases(data, band):
    """Neuron index (E then I) and phase of every spike after T_START, and
    the number of neurons."""
    trains = data['trains_E'] + data['trains_I']
    idx, theta = spike_phases_population(trains, data['dt'], T_START,
                                         data['t_end'], band, edge=EDGE)
    return idx, theta, len(trains)


def analyse(name):
    data = simulate(name)
    f, S = network_psd(data)
    f_peak, band = phase_band(data)
    idx, theta, N = spike_phases(data, band)
    M = np.bincount(idx, minlength=N)
    ppc_i = ppc_values(idx, theta, N)
    trains = data['trains_E'] + data['trains_I']
    cv = isi_cv_population(trains, T_START, dt=data['dt'])
    d = dict(f=f, S=S, f_peak=f_peak, band=band, theta=theta, ppc=ppc_i,
             locked=rayleigh_p(ppc_i, M) < P_LOCK, cv=cv)
    n_ok = np.isfinite(ppc_i).sum()
    d['fraction'] = {'data': d['locked'].sum() / n_ok}
    for kind, (ppc_s, locked_s) in surrogates(dict(data, name=name),
                                              band).items():
        ok = np.isfinite(ppc_s)
        d['fraction'][kind] = locked_s[ok].mean()
        print(f"{name}, surrogate {kind}: PPC median "
              f"{np.median(ppc_s[ok]):.4f}, locked {locked_s[ok].mean():.1%} "
              f"of {ok.sum()} neurons")
    print(f"{name}: f_peak {f_peak:.0f} Hz, band {band[0]:.0f}-{band[1]:.0f} Hz, "
          f"spikes/neuron {np.median(M):.0f}, "
          f"PPC median {np.nanmedian(ppc_i):.3f} "
          f"(10-90%: {np.nanpercentile(ppc_i, 10):.3f}.."
          f"{np.nanpercentile(ppc_i, 90):.3f}), "
          f"locked {d['locked'].sum() / n_ok:.0%} of {n_ok} neurons, "
          f"CV median {np.nanmedian(cv):.2f}")
    return d


def plot(data):
    fig = plt.figure(figsize=(7.2, 7.2))
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.75])
    axA, axB = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    axC, axD = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    axE = fig.add_subplot(grid[2, :])
    axes = (axA, axB, axC, axD, axE)

    for name, d in data.items():
        c = COLORS[name]
        sel = (d['f'] > 0) & (d['f'] <= F_MAX)
        axA.semilogy(d['f'][sel], d['S'][sel], color=c, lw=1,
                     label=f"{name}: $f_{{peak}}$ = {d['f_peak']:.0f} Hz")
        axA.axvspan(*d['band'], color=c, alpha=0.15, lw=0)
    axA.set_xlim(0, F_MAX)
    axA.set_xlabel('Frequency (Hz)')
    axA.set_ylabel('PSD of r(t) (Hz$^2$/Hz)')
    axA.legend(frameon=False)

    for name, d in data.items():
        axB.hist(d['theta'], bins=PHASE_BINS, density=True, histtype='step',
                 color=COLORS[name], lw=1, label=name)
    axB.axhline(1 / (2 * np.pi), color='0.6', lw=0.6, ls='--',
                label='Uniform')
    axB.set_xlim(-np.pi, np.pi)
    axB.set_xticks(*PHASE_TICKS)
    axB.set_xlabel('Spike phase in $r_{-i}(t)$ (rad)')
    axB.set_ylabel('Probability density')
    # SR's sharp peak would flatten AI and SI: the axis is cut, its height
    # written next to it
    top = max(np.histogram(d['theta'], PHASE_BINS, density=True)[0].max()
              for name, d in data.items() if name != 'SR')
    axB.set_ylim(0, 2.2 * top)
    if 'SR' in data:
        h, _ = np.histogram(data['SR']['theta'], PHASE_BINS, density=True)
        k = np.argmax(h)
        if h[k] > 2.2 * top:
            x = 0.5 * (PHASE_BINS[k] + PHASE_BINS[k + 1])
            axB.annotate(f'SR: {h[k]:.1f}', (x, 2.2 * top),
                         xytext=(x - 0.9, 2.05 * top), ha='right',
                         va='center', arrowprops=dict(arrowstyle='->', lw=0.6))
    axB.legend(frameon=False, loc='upper right')

    for name, d in data.items():
        c = COLORS[name]
        x = d['ppc'][np.isfinite(d['ppc'])]
        axC.hist(x, bins=PPC_BINS, density=True, histtype='stepfilled',
                 color=c, alpha=0.3, lw=0)
        axC.hist(x, bins=PPC_BINS, density=True, histtype='step', color=c,
                 lw=1, label=f"{name}: {np.median(x):.2f} "
                             f"({d['locked'].sum() / x.size:.0%})")
    axC.axvline(0, color='0.6', lw=0.6, ls='--')
    axC.set_xlim(PPC_BINS[0], PPC_BINS[-1])
    # a peak far above the others (AR: many spikes per neuron, so a narrow
    # distribution) would flatten them: the axis is cut, its height written
    # next to it
    peaks = {name: np.histogram(d['ppc'][np.isfinite(d['ppc'])], PPC_BINS,
                                density=True)[0] for name, d in data.items()}
    order = sorted(peaks, key=lambda n: peaks[n].max())
    top = peaks[order[-1]].max()
    if len(order) > 1 and top > 2 * peaks[order[-2]].max():
        top = 1.4 * peaks[order[-2]].max()
        k = np.argmax(peaks[order[-1]])
        x = 0.5 * (PPC_BINS[k] + PPC_BINS[k + 1])
        axC.annotate(f'{order[-1]}: {peaks[order[-1]][k]:.0f}', (x, top),
                     xytext=(x + 0.12, 0.92 * top), ha='left', va='center',
                     arrowprops=dict(arrowstyle='->', lw=0.6))
    axC.set_ylim(0, top)
    axC.set_xlabel('PPC$_i$')
    axC.set_ylabel('Probability density')
    axC.legend(frameon=False, loc='upper right', title='Median (locked)',
               title_fontsize=FONTSIZE, alignment='left')

    for name, d in data.items():
        ok = np.isfinite(d['ppc']) & np.isfinite(d['cv'])
        for sel, color in ((ok & ~d['locked'], '0.6'),
                           (ok & d['locked'], COLORS[name])):
            axD.scatter(d['cv'][sel], d['ppc'][sel], s=1, color=color,
                        alpha=0.15, lw=0, rasterized=True)
        axD.plot(np.median(d['cv'][ok]), np.median(d['ppc'][ok]), 'o',
                 color=COLORS[name], mec='w', mew=0.8, ms=6)
    axD.plot([], [], 'o', color='0.3', mec='w', mew=0.8, ms=6, label='Median')
    axD.scatter([], [], s=6, color='0.6', label=f'p > {P_LOCK:g}')
    axD.axvline(1, color='0.6', lw=0.6, ls='--')
    axD.text(1.02, 0.02, 'Poisson', transform=axD.get_xaxis_transform(),
             color='0.4', va='bottom')
    axD.set_xlim(0, 1.6)
    axD.set_ylim(PPC_BINS[0], 1.05)
    axD.set_xlabel('ISI CV')
    axD.set_ylabel('PPC$_i$')
    axD.legend(frameon=False, loc='upper right', markerscale=0.8)

    names = list(data)
    x = np.arange(len(names))
    width = 0.27
    for k, kind in enumerate(SURROGATES):
        values = [100 * data[n]['fraction'][kind] for n in names]
        colors = [COLORS[n] for n in names]
        axE.bar(x + (k - 1) * width, values, width,
                color=colors if kind == 'data' else 'w', edgecolor=colors,
                lw=0.8, hatch=HATCHES[kind])
        for xi, v in zip(x + (k - 1) * width, values):
            axE.text(xi, v + 2, f'{v:.0f}%' if v >= 10 else f'{v:.1f}%',
                     ha='center', va='bottom', fontsize=FONTSIZE - 1)
    axE.axhline(100 * P_LOCK, color='0.4', lw=0.6, ls='--')
    axE.text(len(names) - 0.45, 100 * P_LOCK + 1, f'{100 * P_LOCK:g}%',
             color='0.4', va='bottom', ha='left')
    axE.set_xticks(x, names)
    axE.set_xlim(-0.6, len(names) - 0.2)
    axE.set_ylim(0, 112)
    axE.set_yticks([0, 25, 50, 75, 100])
    axE.set_ylabel('Significantly locked (%)')
    axE.legend(handles=[Patch(facecolor='0.55' if kind == 'data' else 'w',
                              edgecolor='0.35', hatch=HATCHES[kind],
                              label=label)
                        for kind, label in SURROGATES.items()],
               frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0),
               ncols=3, handlelength=1.4, borderaxespad=0.1)

    for ax in axes:
        style(ax)
    fig.tight_layout()
    panel_labels(fig, axes, 'ABCDE')
    return fig


if __name__ == '__main__':
    save(plot({name: analyse(name) for name in REGIMES_SHOWN}), 'Fig_ppc')
