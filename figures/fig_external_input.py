# Figure: validation of the external input of the Brunel network
# (network/run_brunel.py): one Poisson source per neuron, at
# rate C_E*nu_ext, connected one-to-one, that draws a Poisson number n of
# spikes per time step, against
#   - a PoissonGroup at the same rate (one spike per step at most, with
#     probability rate*dt; rate*dt = eta here, so it saturates at 1/dt for
#     eta >= 1), the listing that run_brunel's source replaces
#   - Brian's PoissonInput (C_E independent afferents at nu_ext, a binomial
#     number of spikes per step), an independent reference
#   - the theory of a LIF neuron driven by Poisson input
# In every case the inputs that arrive while the neuron is refractory are
# lost. The neurons are not connected to each other.
#   A  rate of the external spikes delivered to a neuron, against eta
#   B  Fano factor of the external spike count in COUNT_WINDOW
#   C  distribution of the number of external spikes per time step, at
#      eta = ETA_C
#   D  free membrane potential (no threshold) at eta = ETA_D
#   E  standard deviation of the free membrane potential, against eta;
#      theory (Campbell): sigma_V = J*sqrt(C_E*nu_ext*tau_m/2)
#   F  firing rate of neurons with threshold, reset and refractory period;
#      theory: Siegert formula, eq. (21) of Brunel (2000), with the external
#      input only (mu = C_E*J*nu_ext*tau_m, sigma = J*sqrt(C_E*nu_ext*tau_m))
#
# Run from the repository root:
#   python figures/fig_external_input.py
# Writes figures/output/Fig_external_input.pdf and .png (about 5 minutes).

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import (Hz, Network, NeuronGroup, PoissonGroup, PoissonInput,
                    SpikeMonitor, StateMonitor, Synapses, defaultclock, mV,
                    ms, second, seed, start_scope)
from scipy.integrate import quad
from scipy.special import erfcx
from scipy.stats import poisson

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'output')      # the figures (PDF and PNG)
sys.path.insert(0, os.path.dirname(HERE))

FONTSIZE = 8
plt.rcParams.update({'font.size': FONTSIZE, 'axes.labelsize': FONTSIZE,
                     'xtick.labelsize': FONTSIZE, 'ytick.labelsize': FONTSIZE})

# parameters of run_brunel
DT = 0.1                   # ms
TAU_M = 20.0               # ms
TAU_REF = 2.0              # ms
J = 0.1                    # mV
V_R, V_TH = 10.0, 20.0     # mV
CE = 1000
NU_THR = V_TH/(J*CE*TAU_M)*1e3             # Hz, 10 Hz

ETAS = np.round(np.arange(0.2, 4.01, 0.2), 1)
N_CELLS = 500              # neurons per run
N_COUNT = 100              # sources whose spikes are counted (A-C)
N_V = 100                  # neurons whose free potential is recorded (D, E)
T_START = 0.1              # s, transient left out (5 tau_m)
T_END = 1.1                # s
COUNT_WINDOW = 10.0        # ms
ETA_C = 2.0
ETA_D = 0.8
T_TRACE = 100.0            # ms of the traces in D
SEED = 12345

# implemented source; listing; reference (Okabe-Ito colors)
METHODS = {'count': dict(label='Poisson count per step (implemented)',
                         color='#0072B2', marker='o'),
           'group': dict(label='PoissonGroup (listing)',
                         color='#D55E00', marker='s'),
           'input': dict(label='PoissonInput (reference)',
                         color='#009E73', marker='^')}
THEORY = dict(color='0.55', lw=1.5, zorder=1)


def style(ax):
    for spine in ('right', 'top'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE)


def simulate(method, eta, spiking):
    """Neurons driven by the external input alone. spiking: threshold,
    reset and refractory period as in run_brunel; otherwise the threshold
    is never reached and v is the free membrane potential. Returns the
    spikes of the neurons, the free potentials (spiking=False) and the
    external spikes (n per event) of the first N_COUNT sources."""
    start_scope()
    seed(SEED)
    defaultclock.dt = DT*ms
    tau_m, V_L, V_r, V_th, J_ = TAU_M*ms, 0*mV, V_R*mV, V_TH*mV, J*mV
    nu_ext = eta*NU_THR*Hz
    G = NeuronGroup(N_CELLS, 'dv/dt = -(v - V_L)/tau_m : volt (unless refractory)',
                    threshold='v >= V_th' if spiking else 'v > 1*volt',
                    reset='v = V_r', refractory=TAU_REF*ms, method='exact',
                    namespace=dict(tau_m=tau_m, V_L=V_L, V_r=V_r, V_th=V_th))
    if spiking:
        G.v = 'V_r + rand()*(V_th - V_r)'
    else:
        G.v = eta*V_TH*mV                  # mean free potential
    objects = []                 # run in an explicit Network, as run()
                                 # only collects the local variables
    if method == 'count':
        # the source of run_brunel
        P = NeuronGroup(N_CELLS, 'n : 1', threshold='n > 0',
                        namespace={'rate_ext': CE*nu_ext})
        P.run_regularly('n = poisson(rate_ext*dt)', when='start')
        S = Synapses(P, G, namespace={'J': J_},
                     on_pre='v_post += n_pre*J*int(not_refractory_post)')
        S.connect(j='i')
        objects += [P, S, SpikeMonitor(P[:N_COUNT], variables='n')]
    elif method == 'group':
        P = PoissonGroup(N_CELLS, rates=CE*nu_ext)
        S = Synapses(P, G, on_pre='v_post += J*int(not_refractory_post)',
                     namespace={'J': J_})
        S.connect(j='i')
        objects += [P, S, SpikeMonitor(P[:N_COUNT])]
    else:
        objects.append(PoissonInput(G, 'v', N=CE, rate=nu_ext,
                                    weight=f'{J}*mV*int(not_refractory)'))
    spikes = SpikeMonitor(G)
    v = None if spiking else StateMonitor(G, 'v', record=np.arange(N_V))
    net = Network(G, spikes, *objects)
    if v is not None:
        net.add(v)
    net.run(T_END*second)
    out = dict(i=np.asarray(spikes.i), t=np.asarray(spikes.t/second))
    if v is not None:
        out['v'] = np.asarray(v.v/mV)[:, int(round(T_START*1e3/DT)):]
    if method != 'input':
        mon = objects[-1]
        out['ext_i'] = np.asarray(mon.i)
        out['ext_t'] = np.asarray(mon.t/ms)
        out['ext_n'] = (np.asarray(mon.n) if method == 'count'
                        else np.ones(len(mon.i)))
    return out


def input_stats(sim):
    """Delivered rate (Hz), mean Fano factor of the counts in COUNT_WINDOW
    and the number of external spikes in every time step (after T_START)
    of the counted sources."""
    late = sim['ext_t'] >= T_START*1e3
    i, t, n = sim['ext_i'][late], sim['ext_t'][late], sim['ext_n'][late]
    T = (T_END - T_START)*1e3                                     # ms
    rate = n.sum()/(N_COUNT*T*1e-3)
    n_win = int(T/COUNT_WINDOW)
    counts = np.zeros((N_COUNT, n_win))
    w = ((t - T_START*1e3)/COUNT_WINDOW).astype(int)
    keep = w < n_win
    np.add.at(counts, (i[keep], w[keep]), n[keep])
    fano = np.mean(counts.var(axis=1)/counts.mean(axis=1))
    n_steps = int(round(T/DT))
    per_step = np.concatenate([n, np.zeros(N_COUNT*n_steps - len(n))])
    return rate, fano, per_step


def siegert(eta):
    """Firing rate (Hz) of a LIF neuron driven by the external input alone,
    in the diffusion approximation (Brunel 2000, eq. 21)."""
    mu = eta*V_TH
    sigma = J*np.sqrt(CE*eta*NU_THR*1e-3*TAU_M)
    with np.errstate(over='ignore'):
        integral, _ = quad(lambda u: erfcx(-u), (V_R - mu)/sigma,
                           (V_TH - mu)/sigma)
    if not np.isfinite(integral):          # far below threshold: silent
        return 0.0
    return 1e3/(TAU_REF + TAU_M*np.sqrt(np.pi)*integral)


def compute():
    res = {m: dict(rate=[], fano=[], sigma_v=[], fire=[]) for m in METHODS}
    for m in METHODS:
        for eta in ETAS:
            free = simulate(m, eta, spiking=False)
            fire = simulate(m, eta, spiking=True)
            if m != 'input':
                rate, fano, per_step = input_stats(free)
                res[m]['rate'].append(rate)
                res[m]['fano'].append(fano)
                if eta == ETA_C:
                    res[m]['per_step'] = per_step
            res[m]['sigma_v'].append(free['v'].std(axis=1).mean())
            if eta == ETA_D:
                res[m]['trace'] = free['v'][0, :int(T_TRACE/DT)]
            late = fire['t'] >= T_START
            res[m]['fire'].append(late.sum()/(N_CELLS*(T_END - T_START)))
            print(f"{m:5s} eta = {eta:.1f}: sigma_V "
                  f"{res[m]['sigma_v'][-1]:.3f} mV, rate "
                  f"{res[m]['fire'][-1]:.1f} Hz" +
                  (f", input {res[m]['rate'][-1]/1e3:.2f} kHz, Fano "
                   f"{res[m]['fano'][-1]:.3f}" if m != 'input' else ''),
                  flush=True)
    return res


def plot(res):
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6))
    (ax_rate, ax_fano, ax_dist), (ax_trace, ax_sigma, ax_fire) = axes
    eta_fine = np.linspace(ETAS[0], ETAS[-1], 200)

    def points(ax, key, methods=METHODS):
        for m in methods:
            s = METHODS[m]
            ax.plot(ETAS, np.asarray(res[m][key]) / (1e3 if key == 'rate' else 1),
                    s['marker'], color=s['color'], markersize=4,
                    markeredgewidth=0, label=s['label'], zorder=3)

    # A: delivered external rate
    ax_rate.plot(eta_fine, CE*NU_THR*eta_fine/1e3, **THEORY,
                 label='theory')
    ax_rate.axhline(1/DT, color='0.55', lw=0.8, ls=':', zorder=1)
    ax_rate.text(ETAS[-1], 1/DT + 0.8, '1/dt', ha='right', va='bottom',
                 color='0.35')
    points(ax_rate, 'rate', ('count', 'group'))
    ax_rate.set_ylabel(r'input rate (kHz)')

    # B: Fano factor of the external counts
    ax_fano.plot(eta_fine, np.ones_like(eta_fine), **THEORY)
    ax_fano.plot(eta_fine, 1 - np.minimum(eta_fine*CE*NU_THR*DT*1e-3, 1),
                 color=METHODS['group']['color'], lw=0.8, ls='--', zorder=1)
    points(ax_fano, 'fano', ('count', 'group'))
    ax_fano.set_ylim(-0.05, 1.25)
    ax_fano.set_ylabel(f'Fano factor ({COUNT_WINDOW:g} ms)')

    # C: external spikes per time step at ETA_C
    k = np.arange(0, 10)
    lam = ETA_C*CE*NU_THR*DT*1e-3
    ax_dist.bar(k, poisson.pmf(k, lam), width=0.7, color='0.82',
                label=f'Poisson({lam:g})')
    for m in ('count', 'group'):
        h = np.bincount(res[m]['per_step'].astype(int), minlength=len(k))
        h = h[:len(k)]/len(res[m]['per_step'])
        show = h > 0
        ax_dist.plot(k[show], h[show], METHODS[m]['marker'],
                     color=METHODS[m]['color'], markersize=4,
                     markeredgewidth=0)
    ax_dist.set_xticks(k[::2])
    ax_dist.set_xlabel('spikes per step')
    ax_dist.set_ylabel('probability')
    ax_dist.set_title(rf'$\eta$ = {ETA_C:g}', fontsize=FONTSIZE)
    ax_dist.legend(frameon=False, fontsize=FONTSIZE - 1, loc='upper right')

    # D: free membrane potential at ETA_D
    t = np.arange(int(T_TRACE/DT))*DT
    for m in ('count', 'group'):
        ax_trace.plot(t, res[m]['trace'], color=METHODS[m]['color'], lw=0.6)
    ax_trace.axhline(ETA_D*V_TH, color='0.55', lw=0.8, ls=':', zorder=1)
    ax_trace.set_xlim(0, T_TRACE)
    ax_trace.set_xlabel('t (ms)')
    ax_trace.set_ylabel('free V (mV)')
    ax_trace.set_title(rf'$\eta$ = {ETA_D:g}', fontsize=FONTSIZE)

    # E: fluctuations of the free membrane potential
    ax_sigma.plot(eta_fine,
                  J*np.sqrt(CE*eta_fine*NU_THR*1e-3*TAU_M/2), **THEORY)
    points(ax_sigma, 'sigma_v')
    ax_sigma.set_ylim(0, None)
    ax_sigma.set_ylabel(r'$\sigma_V$ of free V (mV)')

    # F: firing rate of unconnected neurons
    ax_fire.plot(eta_fine, [siegert(e) for e in eta_fine], **THEORY)
    points(ax_fire, 'fire')
    ax_fire.set_ylabel('firing rate (Hz)')

    for ax in (ax_rate, ax_fano, ax_sigma, ax_fire):
        ax.set_xlim(0, ETAS[-1] + 0.2)
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.axvline(1, color='0.85', lw=0.8, zorder=0)
        ax.set_xlabel(r'$\eta = \nu_{ext}/\nu_{thr}$')
    for ax in axes.ravel():
        style(ax)

    handles = [plt.Line2D([], [], **{k: v for k, v in THEORY.items()
                                     if k != 'zorder'}, label='theory')]
    handles += [plt.Line2D([], [], ls='', marker=s['marker'],
                           color=s['color'], markersize=5, label=s['label'])
                for s in METHODS.values()]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
               fontsize=FONTSIZE, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.5, w_pad=1.2)
    for ax, letter in zip(axes.ravel(), 'ABCDEF'):
        ax.text(-0.3, 1.08, letter, transform=ax.transAxes, fontsize=10,
                fontweight='bold', va='bottom', ha='left')
    return fig


if __name__ == '__main__':
    fig = plot(compute())
    for ext in ('pdf', 'png'):
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, f'Fig_external_input.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print('saved', path)
