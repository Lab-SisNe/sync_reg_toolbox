# From discrete spikes to a continuous population-activity proxy: for each
# regime of the Brunel network, spike rasters of 50 E and 50 I neurons, the
# filtered population activities S_E(t) and S_I(t), the phenomenological
# LFP proxy L(t) = w_E S_E(t) + w_I S_I(t) on a common time axis, and the
# normalized PSDs of the E population rate and of L.
#
# Run from the repository root:
#   python figures/lfp_proxy.py              # all four regimes
#   python figures/lfp_proxy.py SI_fast      # one regime

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import Hz, second

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from measures.LFP import phenomenological_lfp
from measures.PSD import psd
from network.run_brunel import REGIMES, run_brunel

# illustrative proxy parameters, the same for all regimes
TAU_E = 5e-3                # s
TAU_I = 10e-3               # s
W_E = 1.0
W_I = 0.5

T_START = 0.2               # s, transient excluded from the PSD
# s, time window shown on the left: a few cycles of each regime's rhythm
WINDOWS = {'SR': (1.0, 1.05), 'SI_fast': (1.0, 1.1), 'AI': (1.0, 1.1),
           'SI_slow': (1.0, 1.3)}
N_SHOW = 50                 # neurons shown per population
F_MAX = 400                 # Hz, displayed frequency range of the PSD

BLUE, ORANGE = '#2a78d6', '#eb6834'
INK, INK_MUTED = '#0b0b0b', '#52514e'


def normalized_psd(signal, dt):
    """PSD after the transient, normalized to unit area over 0..F_MAX."""
    f, S = psd(signal[int(T_START / dt):], dt, segment_length=0.4)
    keep = f <= F_MAX
    f, S = f[keep], S[keep]
    return f, S / (S.sum() * (f[1] - f[0]))


def plot_regime(name, result, path):
    L, S_E, S_I, dt = phenomenological_lfp(result, TAU_E, TAU_I, W_E, W_I)
    t = np.arange(len(L)) * dt
    window = WINDOWS[name]
    show = (t >= window[0]) & (t < window[1])
    t_ms = t[show] * 1e3

    fig = plt.figure(figsize=(12, 7.5))
    grid = fig.add_gridspec(4, 2, width_ratios=[2.2, 1],
                            height_ratios=[1.6, 1, 1, 1])
    ax_raster = fig.add_subplot(grid[0, 0])
    axes = [ax_raster] + [fig.add_subplot(grid[r, 0], sharex=ax_raster)
                          for r in (1, 2, 3)]
    ax_psd = fig.add_subplot(grid[:, 1])

    # rasters: E neurons 0..49 below, I neurons 0..49 above
    for k, (mon, color, label) in enumerate([(result['spE'], BLUE, 'E'),
                                             (result['spI'], ORANGE, 'I')]):
        ts = np.asarray(mon.t / second)
        ids = np.asarray(mon.i)
        keep = (ids < N_SHOW) & (ts >= window[0]) & (ts < window[1])
        ax_raster.plot(ts[keep] * 1e3, ids[keep] + k * N_SHOW, '|',
                       color=color, ms=3)
    ax_raster.set_ylim(-1, 2 * N_SHOW)
    ax_raster.set_yticks([N_SHOW / 2, 1.5 * N_SHOW],
                         [f'{N_SHOW} E', f'{N_SHOW} I'])
    for label, color in zip(ax_raster.get_yticklabels(), (BLUE, ORANGE)):
        label.set_color(color)
    ax_raster.set_title('spike rasters', loc='left', fontsize=10)

    for ax, y, color, label in [
            (axes[1], S_E, BLUE, f'$S_E(t)$, $\\tau_E$ = {TAU_E * 1e3:g} ms'),
            (axes[2], S_I, ORANGE, f'$S_I(t)$, $\\tau_I$ = {TAU_I * 1e3:g} ms'),
            (axes[3], L, INK, f'$L(t) = {W_E:g}\\,S_E + {W_I:g}\\,S_I$')]:
        ax.plot(t_ms, y[show], color=color, lw=1.2)
        ax.set_ylabel('Hz')
        ax.set_title(label, loc='left', fontsize=10)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel('time (ms)')

    rate_E = np.asarray(result['rateE'].rate / Hz)
    f, P_rate = normalized_psd(rate_E, dt)
    f, P_L = normalized_psd(L, dt)
    ax_psd.semilogy(f, P_rate, color=BLUE, lw=1.2, label='E population rate')
    ax_psd.semilogy(f, P_L, color=INK, lw=1.5, label='proxy $L(t)$')
    ax_psd.set_xlim(0, F_MAX)
    ax_psd.set_xlabel('frequency (Hz)')
    ax_psd.set_ylabel(f'normalized PSD (1/Hz, unit area on 0–{F_MAX} Hz)')
    ax_psd.set_title('Power spectral density', loc='left', fontsize=10)
    ax_psd.legend(fontsize=8)

    fig.suptitle(f'{name.replace("_", " ")} regime '
                 f'(g = {result["g"]:g}, η = {result["eta"]:g})',
                 x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

    k0 = int(T_START / dt)
    print(f"{name:8s} rate E {rate_E[k0:].mean():6.1f} Hz | PSD peak: "
          f"rate {f[np.argmax(P_rate[1:]) + 1]:5.1f} Hz, "
          f"L {f[np.argmax(P_L[1:]) + 1]:5.1f} Hz | figure {path}")


if __name__ == '__main__':
    names = sys.argv[1:] or list(REGIMES)
    for name in names:
        result = run_brunel(**REGIMES[name])
        plot_regime(name, result,
                    os.path.join(ROOT, 'tests/output', f'lfp_proxy_{name}.png'))
