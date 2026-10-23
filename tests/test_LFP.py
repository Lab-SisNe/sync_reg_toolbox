# Tests of measures/LFP.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_LFP.py

from types import SimpleNamespace

import numpy as np
from brian2 import mV, ms

from helpers import COLORS, DT, fake_result, legend, modulated_poisson, \
    on_grid, panels, raster, save, spike_monitor, style
from measures.LFP import filtered_population_activity, lfp_proxy, \
    lfp_rate_proxy, phenomenological_lfp, synaptic_currents
from measures.pop_rate_kernel import kernel_rate

rng = np.random.default_rng(0)
T = 5.0                     # s
TAU_E, TAU_I = 5e-3, 10e-3  # s


# --- 1. Filtered spikes: one spike gives the kernel exp(-t/tau) / tau ------

S = filtered_population_activity(spike_monitor([np.array([0.01])]), 2, TAU_E,
                                 DT, 0.1)
t = np.arange(len(S)) * DT
after = t >= 0.01 - 1e-12
assert np.allclose(S[after], np.exp(-(t[after] - 0.01) / TAU_E) / TAU_E / 2)
assert np.all(S[~after] == 0)
assert np.isclose(S.sum() * DT, 1 / 2, atol=0.01)       # unit area / N


# --- 2. Phenomenological proxy of rhythmic E and I populations ------------

m, f = 0.8, 20.0
cells_E = [on_grid(modulated_poisson(20, m, f, T, rng)) for _ in range(400)]
cells_I = [on_grid(modulated_poisson(20, m, f, T, rng)) for _ in range(100)]
result = fake_result(cells_E, cells_I, T)
L, S_E, S_I, dt = phenomenological_lfp(result, TAU_E, TAU_I, 1.0, 0.5)
assert np.allclose(L, S_E + 0.5 * S_I)
inside = np.arange(len(L)) * dt > 0.1                   # after the onset
for S_X in (S_E, S_I):                                  # unit area: mean = rate
    assert abs(S_X[inside].mean() / 20 - 1) < 0.03


def depth(signal, freq):
    """Modulation depth of signal at freq (projection on cos and sin)."""
    tt = np.arange(len(signal)) * DT
    keep = tt > 0.1
    c = 2 * np.mean(signal[keep] * np.cos(2 * np.pi * freq * tt[keep]))
    s = 2 * np.mean(signal[keep] * np.sin(2 * np.pi * freq * tt[keep]))
    return np.hypot(c, s) / signal[keep].mean()


# an exponential kernel keeps 1 / sqrt(1 + (2 pi f tau)^2) of a rhythm
F = np.array([5, 10, 20, 40, 80, 160])
damping = {tau: [] for tau in (TAU_E, TAU_I)}
for freq in F:
    cells = spike_monitor([on_grid(modulated_poisson(20, m, freq, T, rng))
                           for _ in range(400)])
    for tau in damping:
        S_X = filtered_population_activity(cells, 400, tau, DT, T)
        damping[tau].append(depth(S_X, freq) / m)
for tau, values in damping.items():
    theory = 1 / np.sqrt(1 + (2 * np.pi * F * tau) ** 2)
    print(f"tau = {tau * 1e3:g} ms: kept fraction", np.round(values, 3),
          " theory", np.round(theory, 3))
    assert np.allclose(values, theory, atol=0.04)


# --- 3. Synaptic currents of a hand-made network --------------------------

# 2 E and 1 I presynaptic cells, 4 targets; E cell 0 -> targets 0 and 1,
# I cell 0 -> target 0; E cell 0 spikes at 0.1 s, I cell 0 at 0.2 s
toy = fake_result([np.array([0.1]), np.array([])], [np.array([0.2])], 0.5,
                  J=0.1 * mV, D=1.5 * ms, g=5.0, synapse='delta',
                  S_E=SimpleNamespace(i=np.array([0, 0]), j=np.array([0, 1]),
                                      source=SimpleNamespace(N=2)),
                  S_I=SimpleNamespace(i=np.array([0]), j=np.array([0]),
                                      source=SimpleNamespace(N=1)))
toy['NE'], toy['NI'] = 2, 2                       # 4 targets in total
I_E, I_I, dt = synaptic_currents(toy, n_sample=None)
k_E, k_I = int(round(0.1015 / DT)), int(round(0.2015 / DT))
# delta synapses: 2 pulses of J = 0.1 mV in one step of 0.1 ms, over 4 cells
assert np.isclose(I_E[k_E], 0.1 * 2 / 0.1 / 4) and np.isclose(I_E.sum(), I_E[k_E])
assert np.isclose(I_I[k_I], -5 * 0.1 / 0.1 / 4) and np.isclose(I_I.sum(), I_I[k_I])
L_net, _ = lfp_proxy(toy, w_E=1, w_I=1, n_sample=None)
assert np.allclose(L_net, I_E + I_I)

# exponential synapses: each arriving spike adds J / tau_syn, then decays
toy.update(synapse='exponential', tau_syn_E=2 * ms, tau_syn_I=5 * ms)
I_E, I_I, dt = synaptic_currents(toy, n_sample=None)
lag = np.arange(len(I_E) - k_E) * DT
assert np.allclose(I_E[k_E:], 0.1 * 2 / 2.0 / 4 * np.exp(-lag / 2e-3))
assert np.all(I_E[:k_E] == 0)


# --- 4. Gaussian-smoothed rate = kernel-smoothed rate of the network ------

L_rate, dt = lfp_rate_proxy(result, sigma=2e-3)
t_n, r_E, r_I = kernel_rate(result, 2e-3)
whole = (400 * r_E + 100 * r_I) / 500
inner = slice(1000, -1000)
assert np.allclose(L_rate[inner], whole[inner], rtol=1e-3, atol=1e-6)


# --- Figure ---------------------------------------------------------------

fig, ax = panels(3, width=2.0)
window = (1.0, 1.2)
raster(ax[0], [ts[(ts >= window[0]) & (ts < window[1])] - window[0]
               for ts in cells_E[:30]], color=COLORS[0])
for n, ts in enumerate(cells_I[:30]):
    ts = ts[(ts >= window[0]) & (ts < window[1])] - window[0]
    ax[0].plot(ts * 1e3, np.full(ts.size, 30 + n), 'o', color=COLORS[2],
               markersize=1)
ax[0].set_yticks([15, 45], ['E', 'I'])
ax[0].set_xlabel('t (ms)')
ax[0].set_title(f'{f:g} Hz rhythmic populations')

tt = np.arange(len(L)) * DT
show = (tt >= window[0]) & (tt < window[1])
ax[1].plot((tt[show] - window[0]) * 1e3, S_E[show], color=COLORS[0], lw=1,
           label=r'$S_E$, $\tau_E$ = 5 ms')
ax[1].plot((tt[show] - window[0]) * 1e3, S_I[show], color=COLORS[2], lw=1,
           label=r'$S_I$, $\tau_I$ = 10 ms')
ax[1].plot((tt[show] - window[0]) * 1e3, L[show], color='k', lw=1,
           label=r'$L = S_E + 0.5\,S_I$')
ax[1].set_xlabel('t (ms)')
ax[1].set_ylabel('Hz')
legend(ax[1])

f_line = np.logspace(0.5, 2.3, 100)
for (tau, values), color in zip(damping.items(), (COLORS[0], COLORS[2])):
    ax[2].semilogx(f_line, 1 / np.sqrt(1 + (2 * np.pi * f_line * tau) ** 2),
                   color=color, lw=1)
    ax[2].semilogx(F, values, 'o', color=color, markersize=3,
                   label=rf'$\tau$ = {tau * 1e3:g} ms')
ax[2].set_xlabel('rhythm frequency f (Hz)')
ax[2].set_ylabel('fraction of the rhythm kept')
legend(ax[2])

style(ax)
save(fig, 'test_LFP')
