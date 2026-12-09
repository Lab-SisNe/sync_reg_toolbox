# Figure: from spikes to a continuous population signal, in the SI reference
# simulation (REGIMES of sync_reg_toolbox/network/run_brunel.py, D = 2 ms):
#   A  spike raster of the first 100 excitatory (blue) and 25 inhibitory
#      (red) neurons
#   B  the E and I population spike trains filtered by causal exponential
#      kernels, S_E(t) (tau_E) and S_I(t) (tau_I)
#   C  the phenomenological LFP proxy L(t) = w_E S_E(t) + w_I S_I(t)
#      (sync_reg_toolbox.measures.LFP, default weights)
#   D  PSD of the excitatory rate (bins of dt) and of L(t), each normalized
#      to unit area, from the spikes after T_START
#
# Run from the repository root:
#   python figures/fig_lfp_proxy.py
# Writes figures/output/Fig_lfp_proxy.svg and .pdf.

import matplotlib.pyplot as plt
import numpy as np

from sync_reg_toolbox.measures.LFP import (
    filtered_population_activity, phenomenological_lfp)
from sync_reg_toolbox.measures.PSD import psd
from sync_reg_toolbox.measures.pop_rate import binned_rate
from settings import SEGMENT, T_START, panel_labels, save, simulate, style

REGIME = 'SI'
TAU_E, TAU_I = 5e-3, 10e-3     # s, kernels of S_E and S_I (as phenomenological_lfp)
N_E, N_I = 100, 25             # neurons in the raster
WINDOW = (T_START, T_START + 0.4)   # s, time window of A-C
E_COLOR, I_COLOR, L_COLOR = 'C0', 'C3', 'purple'


def analyse():
    data = simulate(REGIME)
    dt, t_end = data['dt'], data['t_end']
    S_E = filtered_population_activity(data['trains_E'], TAU_E, dt, t_end)
    S_I = filtered_population_activity(data['trains_I'], TAU_I, dt, t_end)
    L, _, _ = phenomenological_lfp(data['trains_E'], data['trains_I'], dt,
                                   t_end, TAU_E, TAU_I)
    k0 = int(round(T_START / dt))
    _, r_E = binned_rate(data['trains_E'], dt, T_START, t_end, dt=dt)
    spectra = {}
    for key, x in (('r', r_E), ('L', L[k0:])):
        f, S = psd(x, dt, SEGMENT)
        spectra[key] = (f, S / np.trapezoid(S, f))
    return dict(t=np.arange(len(L)) * dt, S_E=S_E, S_I=S_I, L=L,
                raster_E=data['trains_E'][:N_E],
                raster_I=data['trains_I'][:N_I], spectra=spectra)


def plot(res):
    fig = plt.figure(figsize=(6.5, 4.5))
    grid = fig.add_gridspec(3, 3, wspace=1.0, hspace=0.5)
    ax_raster, ax_S, ax_L = (fig.add_subplot(grid[k, :2]) for k in range(3))
    ax_psd = fig.add_subplot(grid[:, 2])

    for offset, trains, color in ((0, res['raster_E'], E_COLOR),
                                  (N_E, res['raster_I'], I_COLOR)):
        for k, ts in enumerate(trains):
            ts = ts[(ts >= WINDOW[0]) & (ts < WINDOW[1])]
            ax_raster.plot(ts, np.full(len(ts), offset + k), 'o', color=color,
                           markersize=1, markeredgewidth=0)
    ax_raster.set_ylim(0, N_E + N_I)
    ax_raster.set_ylabel('Neuron index')

    show = (res['t'] >= WINDOW[0]) & (res['t'] < WINDOW[1])
    t = res['t'][show]
    ax_S.plot(t, res['S_E'][show], color=E_COLOR,
              label=rf'$S_E(t)$, $\tau_E$ = {TAU_E * 1e3:g} ms')
    ax_S.plot(t, res['S_I'][show], color=I_COLOR,
              label=rf'$S_I(t)$, $\tau_I$ = {TAU_I * 1e3:g} ms')
    ax_S.set_ylabel('Filtered rate (Hz)')
    low, high = ax_S.get_ylim()
    ax_S.set_ylim(low, high + 0.5 * (high - low))     # room for the legend
    ax_S.legend(ncols=2, frameon=False, loc='upper center')
    ax_L.plot(t, res['L'][show], color=L_COLOR)
    ax_L.set_ylabel('LFP proxy $L(t)$')
    ax_L.set_xlabel('t (s)')
    for ax in (ax_raster, ax_S, ax_L):
        ax.set_xlim(*WINDOW)

    for key, color, label in (('r', E_COLOR, 'Excitatory rate $r_E(t)$'),
                              ('L', L_COLOR, 'LFP proxy $L(t)$')):
        f, S = res['spectra'][key]
        ax_psd.loglog(f[1:], S[1:], color=color, label=label)
    ax_psd.set_xlim(4, 500)
    ax_psd.set_xlabel('f (Hz)')
    ax_psd.set_ylabel('PSD, unit area (Hz$^{-1}$)')
    ax_psd.legend(frameon=False, loc='lower left')

    for ax in (ax_raster, ax_S, ax_L, ax_psd):
        style(ax)
    panel_labels(fig, [ax_raster, ax_S, ax_L, ax_psd], 'ABCD')
    return fig


if __name__ == '__main__':
    save(plot(analyse()), 'Fig_lfp_proxy')
