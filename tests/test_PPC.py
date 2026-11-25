# Tests of measures/PPC.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_PPC.py

import numpy as np
from scipy.special import i0, i1

from helpers import DT, fake_result, legend, modulated_poisson, on_grid, \
    panels, poisson, save, spike_monitor, style
from measures.PLV import plv_spikes
from measures.PPC import (_spike_analytic, analytic_signal, ppc,
                          ppc_monitor, ppc_pair, ppc_pairs,
                          ppc_pairs_monitor, ppc_spikes, ppc_values,
                          random_pairs, spike_phases_monitor)

rng = np.random.default_rng(0)
F = 40.0                    # Hz, rhythm
BAND = (30, 50)             # Hz
T = 10.0                    # s


# --- 1. The formula: mean cosine over all pairs ---------------------------

for M in (2, 3, 7, 30):
    th = rng.uniform(-np.pi, np.pi, M)
    j, k = np.triu_indices(M, 1)
    assert np.isclose(ppc_spikes(th), np.mean(np.cos(th[j] - th[k])))
assert np.isclose(ppc_spikes([0.4, 0.4, 0.4]), 1)          # aligned
assert np.isclose(ppc_spikes([0, np.pi]), -1)              # opposite pair
assert np.isclose(ppc_spikes([0, np.pi / 2]), 0, atol=1e-12)
assert np.isnan(ppc_spikes([1.0])) and np.isnan(ppc_spikes([]))
idx = rng.integers(0, 5, 200)
th = rng.uniform(-np.pi, np.pi, 200)
values = ppc_values(idx, th, 6)
assert np.isnan(values[5])
assert np.allclose(values[:5], [ppc_spikes(th[idx == i]) for i in range(5)])


# --- 2. No bias: E[PPC] = PLV_pop^2 for any number of spikes M ------------

M_values = np.array([3, 5, 10, 20, 50, 200])
kappas = (0.0, 0.5, 1.0)
ppc_mean, plv2_mean = {}, {}
for kappa in kappas:
    target = (i1(kappa) / i0(kappa)) ** 2
    ppc_mean[kappa], plv2_mean[kappa] = [], []
    for M in M_values:
        th = rng.vonmises(0, kappa, (4000, M)) if kappa else \
            rng.uniform(-np.pi, np.pi, (4000, M))
        ppc_mean[kappa].append(np.mean([ppc_spikes(x) for x in th]))
        plv2_mean[kappa].append(np.mean([plv_spikes(x) ** 2 for x in th]))
    print(f"kappa {kappa}: PLV^2 = {target:.3f}, mean PPC =",
          np.round(ppc_mean[kappa], 3))
    assert np.allclose(ppc_mean[kappa], target, atol=0.02)
    # the squared sample PLV is biased by (1 - PLV^2) / M
    assert np.allclose(plv2_mean[kappa],
                       target + (1 - target) / M_values, atol=0.02)


# --- 3. Removing the neuron's own spikes is exact -------------------------
# z - z_i (kernel method) equals the analytic signal of the rate of the
# other neurons, filtered and Hilbert-transformed from scratch, up to the
# filter's edge effects, which the kernel ignores.

trains = [on_grid(poisson(30, 6.0, rng)) for _ in range(6)]
mon = spike_monitor(trains)
idx, z_kernel = _spike_analytic(mon, DT, 0.0, 6.0, BAND, True, 1.0, 4)
_, theta = spike_phases_monitor(mon, 6, DT, 0.0, 6.0, BAND, edge=1.0)
assert np.allclose(theta, np.angle(z_kernel))
n_steps = int(round(6.0 / DT))
for i in range(6):
    others = np.concatenate([ts for k, ts in enumerate(trains) if k != i])
    counts = np.bincount(np.round(others / DT).astype(int),
                         minlength=n_steps)
    z = analytic_signal(counts.astype(float), 1 / DT, BAND, 4)
    own = np.round(trains[i] / DT).astype(int)
    own = own[(own >= 10000) & (own < n_steps - 10000)]
    err = np.abs(z_kernel[idx == i] - z[own]).max()
    assert err < 1e-3 * np.sqrt(np.mean(np.abs(z) ** 2)), err


# --- 4. Without the rhythm, a neuron still locks to its own spikes --------
# Independent Poisson neurons: PPC > 0 if the neuron is part of the
# population signal, ~0 once it is removed. The bias falls as 1/N.

N_values = np.array([2, 4, 8, 16, 32])
bias_in, bias_out = [], []
for N in N_values:
    trains = [on_grid(poisson(40, T, rng)) for _ in range(N)]
    mon = spike_monitor(trains)
    bias_in.append(np.nanmean(ppc_monitor(mon, N, DT, 0, T, BAND,
                                          exclude_self=False)))
    bias_out.append(np.nanmean(ppc_monitor(mon, N, DT, 0, T, BAND)))
print("Poisson, N =", N_values, ": PPC with self =", np.round(bias_in, 3),
      " without =", np.round(bias_out, 4))
assert bias_in[0] > 0.1 and np.all(np.diff(bias_in) < 0)
assert np.all(np.abs(bias_out) < 0.01)


# --- 5. Rate modulated by the rhythm: PPC = (m / 2)^2 ---------------------
# Rate nu (1 + m cos(2 pi F t)): spike phases have density
# (1 + m cos theta) / 2 pi, whose PLV is m / 2.

m_values = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ppc_mod = []
for m in m_values:
    trains = [on_grid(modulated_poisson(20, m, F, T, rng)) for _ in range(100)]
    trains = [ts[ts < T] for ts in trains]
    ppc_mod.append(np.nanmean(ppc_monitor(spike_monitor(trains), 100, DT, 0,
                                          T, BAND)))
print("modulation m =", m_values, ": PPC =", np.round(ppc_mod, 3),
      " theory:", np.round((m_values / 2) ** 2, 3))
assert np.allclose(ppc_mod, (m_values / 2) ** 2, atol=0.015)


# --- 6. Wrapper on a dict like run_brunel's -------------------------------

trains = [on_grid(modulated_poisson(20, 1.0, F, T, rng)) for _ in range(40)]
trains = [ts[ts < T] for ts in trains]
result = fake_result(trains[:30], trains[30:], T)
ppc_i = ppc(result, BAND)
assert ppc_i.shape == (40,) and abs(np.nanmean(ppc_i) - 0.25) < 0.03
try:
    ppc(result, BAND, t_start=0, t_end=0.15)
    raise AssertionError("a window shorter than 2 edges should raise")
except ValueError:
    pass


# --- 7. Spike-spike PPC_ij: mean cosine over pairs of spikes of i and j ---

a, b = rng.uniform(-np.pi, np.pi, 7), rng.uniform(-np.pi, np.pi, 11)
assert np.isclose(ppc_pair(a, b), np.mean(np.cos(a[:, None] - b[None, :])))
assert np.isclose(ppc_pair([0.3, 0.3], [0.3]), 1)
assert np.isclose(ppc_pair([0.0], [np.pi]), -1)
assert np.isnan(ppc_pair([], [1.0]))
# von Mises phases: E[PPC_ij] = A^2 cos(phi_i - phi_j), A = I1/I0(kappa)
A = i1(1.0) / i0(1.0)
for dphi in (0, np.pi / 3, np.pi / 2, np.pi):
    v = np.mean([ppc_pair(rng.vonmises(0, 1.0, 5), rng.vonmises(dphi, 1.0, 8))
                 for _ in range(4000)])
    assert abs(v - A ** 2 * np.cos(dphi)) < 0.02, (dphi, v)
pairs = random_pairs(10, 45, seed=0)
assert len({tuple(x) for x in pairs}) == 45 and np.all(pairs[:, 0] < pairs[:, 1])


# --- 8. Removing both neurons of a pair is exact --------------------------

trains = [on_grid(poisson(30, 6.0, rng)) for _ in range(5)]
mon = spike_monitor(trains)
pairs = np.array([[0, 1], [2, 4], [3, 0]])
values = ppc_pairs_monitor(mon, 5, DT, 0.0, 6.0, BAND, pairs, edge=1.0)
n_steps = int(round(6.0 / DT))
for (i, j), v in zip(pairs, values):
    others = np.concatenate([ts for k, ts in enumerate(trains)
                             if k not in (i, j)])
    counts = np.bincount(np.round(others / DT).astype(int),
                         minlength=n_steps)
    phase = np.angle(analytic_signal(counts.astype(float), 1 / DT, BAND))

    def theta(ts):
        k = np.round(ts / DT).astype(int)
        return phase[k[(k >= 10000) & (k < n_steps - 10000)]]
    assert np.isclose(v, ppc_pair(theta(trains[i]), theta(trains[j])),
                      atol=1e-4), (i, j)
try:
    ppc_pairs_monitor(mon, 5, DT, 0.0, 6.0, BAND, [[1, 1]])
    raise AssertionError("a pair (i, i) should raise")
except ValueError:
    pass

# without the rhythm: ~0 once i and j are removed, > 0 if they stay in r(t)
trains = [on_grid(poisson(40, T, rng)) for _ in range(4)]
mon = spike_monitor(trains)
pairs = random_pairs(4, 6, seed=0)
pair_in = np.mean(ppc_pairs_monitor(mon, 4, DT, 0, T, BAND, pairs,
                                    exclude_pair=False))
pair_out = np.mean(ppc_pairs_monitor(mon, 4, DT, 0, T, BAND, pairs))
print(f"Poisson, N = 4: PPC_ij with i, j in r(t) = {pair_in:.3f}, "
      f"without = {pair_out:.4f}")
assert pair_in > 0.05 and abs(pair_out) < 0.01


# --- 9. Neurons locked at different phases: PPC_ij = (m/2)^2 cos(dphi) ----
# 80 neurons modulated at phase 0 make the rhythm; each test neuron is
# modulated with a lag dphi (spikes shifted by dphi / (2 pi F)) and paired
# with a test neuron at lag 0; REP pairs per lag.

background = [on_grid(modulated_poisson(20, 1.0, F, T, rng))
              for _ in range(80)]
dphis = np.linspace(0, np.pi, 7)
REP = 8                     # pairs per lag, averaged
reference = [on_grid(modulated_poisson(40, 1.0, F, T, rng))
             for _ in range(REP * len(dphis))]
lagged = [on_grid(modulated_poisson(40, 1.0, F, T, rng) + d / (2 * np.pi * F))
          for d in dphis for _ in range(REP)]
trains = [ts[ts < T] for ts in background + reference + lagged]
mon = spike_monitor(trains)
k = np.arange(REP * len(dphis))
pairs = np.column_stack([80 + k, 80 + len(k) + k])
ppc_lag = ppc_pairs_monitor(mon, len(trains), DT, 0, T, BAND, pairs)
ppc_lag = ppc_lag.reshape(len(dphis), REP).mean(axis=1)
print("phase lag", np.round(dphis, 2), ": PPC_ij =", np.round(ppc_lag, 3),
      " theory:", np.round(0.25 * np.cos(dphis), 3))
assert np.allclose(ppc_lag, 0.25 * np.cos(dphis), atol=0.03)
_, v = ppc_pairs(fake_result(trains[:60], trains[60:80], T), BAND, n_pairs=20,
                 seed=1)
assert v.shape == (20,) and np.nanmean(v) > 0.15


# --- Figure ---------------------------------------------------------------

fig, ax = panels(4)
for kappa, color in zip(kappas, ('k', 'C0', 'C3')):
    target = (i1(kappa) / i0(kappa)) ** 2
    ax[0].axhline(target, color=color, lw=0.6, ls=':')
    ax[0].semilogx(M_values, ppc_mean[kappa], 'o-', color=color, lw=1,
                   markersize=3, label=f'PPC, $\\kappa$={kappa:g}')
    ax[0].semilogx(M_values, plv2_mean[kappa], 's--', color=color, lw=0.6,
                   markersize=2)
ax[0].plot([], [], 's--', color='0.5', lw=0.6, markersize=2,
           label='PLV$^2$')
ax[0].set_xlabel('spikes per neuron M')
ax[0].set_ylabel('mean value')
ax[0].set_title('von Mises phases')
legend(ax[0], ncol=2)

ax[1].semilogx(N_values, bias_in, 'o-', color='C3', lw=1, markersize=3,
               label='neuron in r(t)')
ax[1].semilogx(N_values, bias_out, 'o-', color='k', lw=1, markersize=3,
               label='neuron removed')
ax[1].axhline(0, color='0.6', lw=0.6, ls=':')
ax[1].set_xlabel('neurons N')
ax[1].set_ylabel(r'$\overline{\mathrm{PPC}_i}$')
ax[1].set_title('independent Poisson')
legend(ax[1])

m_line = np.linspace(0, 1, 50)
ax[2].plot(m_line, (m_line / 2) ** 2, color='C3', lw=1,
           label=r'$(m/2)^2$')
ax[2].plot(m_values, ppc_mod, 'o', color='k', markersize=3,
           label='measured')
ax[2].set_xlabel('rate modulation m')
ax[2].set_ylabel(r'$\overline{\mathrm{PPC}_i}$')
ax[2].set_title('modulated Poisson, 40 Hz')
legend(ax[2])

d_line = np.linspace(0, np.pi, 100)
ax[3].plot(d_line, 0.25 * np.cos(d_line), color='C3', lw=1,
           label=r'$(m/2)^2 \cos\Delta\phi$')
ax[3].plot(dphis, ppc_lag, 'o', color='k', markersize=3, label='measured')
ax[3].axhline(0, color='0.6', lw=0.6, ls=':')
ax[3].set_xlabel(r'phase lag $\Delta\phi$ (rad)')
ax[3].set_ylabel(r'$\mathrm{PPC}_{ij}$')
ax[3].set_title('spike-spike, m = 1')
legend(ax[3])

style(ax)
save(fig, 'test_PPC')
