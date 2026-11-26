# Tests of measures/kuramoto.py on cases with known answers.
#
# At each time t, independent neurons whose arrows exp(i psi) have mean c
# give E[rho] = the mean length of the average of N such arrows, which is
# sqrt(pi / (4 N)) for uniform phases (c = 0) and tends to |c| for large N.
#
# Run from the repository root:
#   python tests/test_kuramoto.py

import numpy as np
from scipy.special import i0e, i1e

from helpers import DT, fake_result, legend, on_grid, panels, poisson, save, \
    spike_monitor, style
from measures.kuramoto import (kuramoto_order, kuramoto_order_monitor,
                               kuramoto_profile_monitor, spike_phase)

rng = np.random.default_rng(0)


def mean_resultant(c, n):
    """E|1/n sum_j exp(i psi_j)| for n independent phases with mean arrow
    c: Rice distribution of the sum (complex Gaussian error of variance
    (1 - |c|^2) / n); sqrt(pi / (4 n)) for c = 0."""
    c = np.abs(c)
    s2 = (1 - c ** 2) / (2 * n)
    x = c ** 2 / (4 * s2)
    return np.sqrt(s2 * np.pi / 2) * ((1 + 2 * x) * i0e(x) + 2 * x * i1e(x))


# --- 1. The phase of one neuron -------------------------------------------

psi = spike_phase([0.1, 0.3, 0.4], [0.05, 0.1, 0.2, 0.3, 0.35, 0.4, 0.5])
assert np.all(np.isnan(psi[[0, 5, 6]]))        # before the first, from the last
assert np.allclose(psi[1:5], 2 * np.pi * np.array([0, 0.5, 1, 1.5]))
assert np.all(np.isnan(spike_phase([0.2], [0.1, 0.2, 0.3])))


# --- 2. Who has a phase, and when -----------------------------------------
# A fires at 0.1 and 0.3 s, B at 0.2 and 0.4 s. In [0.2, 0.3) s both have a
# phase, half a cycle apart: rho = 0. In [0.1, 0.2) s only A has one, in
# [0.3, 0.4) s only B: rho = 1. Elsewhere no neuron has one (NaN). The
# window [0.15, 0.35) s also needs the spikes at 0.1 and 0.4 s, outside it.

mon = spike_monitor([on_grid([0.1, 0.3]), on_grid([0.2, 0.4])])
t, rho = kuramoto_profile_monitor(mon, DT, 0.0, 0.5)
k = np.round(t / DT).astype(int)
hand = np.full(t.size, np.nan)
hand[(k >= 1000) & (k < 2000)] = 1
hand[(k >= 2000) & (k < 3000)] = 0
hand[(k >= 3000) & (k < 4000)] = 1
assert np.allclose(rho, hand, equal_nan=True, atol=1e-12)
assert np.isclose(kuramoto_order_monitor(mon, DT, 0.0, 0.5), 2 / 3)
assert np.isclose(kuramoto_order_monitor(mon, DT, 0.15, 0.35), 0.5)
assert np.isnan(kuramoto_order_monitor(mon, DT, 0.45, 0.5))
try:
    kuramoto_order_monitor(mon, DT, 0.3, 0.3)
    raise AssertionError("an empty window should raise")
except ValueError:
    pass


# --- 3. Identical trains: R = 1; two groups in antiphase: R = 0 -----------

P = 0.025
base = np.arange(0.005, 3.0, P)
same = spike_monitor([on_grid(base)] * 20)
assert np.isclose(kuramoto_order_monitor(same, DT, 0.1, 2.9), 1)
anti = spike_monitor([on_grid(base + (P / 2 if n % 2 else 0))
                      for n in range(20)])
assert kuramoto_order_monitor(anti, DT, 0.1, 2.9) < 1e-9


# --- 4. Independent neurons: R = sqrt(pi / (4 N)) -------------------------
# Poisson trains: at any t, the fraction of its interval elapsed is
# uniform. Regular trains with random phases: rho is constant in time, so
# R is averaged over 100 populations.

N_values = np.array([5, 10, 30, 100, 300, 1000])
T = 10.0
R_poisson, R_regular = [], []
for n in N_values:
    trains = [on_grid(poisson(20, T, rng)) for _ in range(n)]
    R_poisson.append(kuramoto_order_monitor(spike_monitor(trains), DT, 1.0,
                                            T - 1.0))
    R_regular.append(np.mean([kuramoto_order_monitor(spike_monitor(
        [np.arange(rng.uniform(0, 0.05), 0.3, 0.05) for _ in range(n)]),
        DT, 0.1, 0.15) for _ in range(100)]))
indep = np.sqrt(np.pi / (4 * N_values))
print("independent, N =", N_values, ": R Poisson =", np.round(R_poisson, 4),
      " regular =", np.round(R_regular, 4), " theory:", np.round(indep, 4))
assert np.allclose(R_poisson, indep, rtol=0.1)
assert np.allclose(R_regular, indep, rtol=0.1)


# --- 5. Jittered copies of a periodic train -------------------------------
# Every spike of every copy moved by N(0, sigma^2). A fraction u into the
# period P, the phase error is -2 pi ((1 - u) e_m + u e_(m+1)) / P to first
# order, of variance (2 pi sigma / P)^2 ((1 - u)^2 + u^2), so the copies'
# mean arrow is c(u) = exp(-var / 2).

P_JITTER = 0.05
n = 200
sigmas = np.array([0.5, 1, 2, 3, 4, 5]) * 1e-3
base = np.arange(0.025, 5.0, P_JITTER)
u = (np.arange(500) + 0.5) / 500
R_jitter, R_jitter_theory = [], []
for s in sigmas:
    trains = [base + s * rng.standard_normal(base.size) for _ in range(n)]
    R_jitter.append(kuramoto_order_monitor(spike_monitor(trains), DT, 0.5,
                                           4.5))
    var = (2 * np.pi * s / P_JITTER) ** 2 * ((1 - u) ** 2 + u ** 2)
    R_jitter_theory.append(np.mean(mean_resultant(np.exp(-var / 2), n)))
print("jitter / period =", sigmas / P_JITTER, ": R =", np.round(R_jitter, 4),
      " theory:", np.round(R_jitter_theory, 4))
assert np.allclose(R_jitter, R_jitter_theory, atol=0.01)


# --- 6. Sparse synchrony: firing in a random fraction p of the cycles -----
# Every spike is on a cycle of a 40 Hz rhythm, but each neuron joins each
# cycle with probability p. A fraction u into a cycle, a neuron last fired
# a >= 0 cycles ago (probability p (1 - p)^a) and fires next b >= 1 cycles
# later (p (1 - p)^(b - 1)), so its phase is 2 pi (a + u) / (a + b) and
#     c(u) = sum_(a, b) p^2 (1 - p)^(a + b - 1) exp(2 pi i (a + u) / (a + b)).
# The intervals differ from neuron to neuron, so R falls quickly with p.

P = 0.025
n = 300
T = 12.0
cycles = np.arange(0.0125, T, P)
p_values = np.array([1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1])
u = np.arange(250) / 250                     # the samples within a cycle
R_sparse, R_sparse_theory = [], []
for p in p_values:
    trains = [on_grid(cycles[rng.random(cycles.size) < p]) for _ in range(n)]
    R_sparse.append(kuramoto_order_monitor(spike_monitor(trains), DT, 3.0,
                                           T - 3.0))
    if p == 1:
        R_sparse_theory.append(1.0)
        continue
    K = int(np.ceil(np.log(1e-12) / np.log(1 - p)))
    a = np.arange(K)[:, None, None]
    b = np.arange(1, K + 1)[None, :, None]
    weight = p ** 2 * (1 - p) ** (a + b - 1)
    c = np.sum(weight * np.exp(2j * np.pi * (a + u) / (a + b)), axis=(0, 1))
    R_sparse_theory.append(np.mean(mean_resultant(c, n)))
print("sparse synchrony, p =", p_values, ": R =", np.round(R_sparse, 3),
      " theory:", np.round(R_sparse_theory, 3))
assert np.allclose(R_sparse, R_sparse_theory, atol=0.01)


# --- 7. The ends of the recording -----------------------------------------
# Just after the start of a recording the neurons with a phase are the
# ones that have just fired for the first time, at phases near 0; just
# before its end, the ones about to fire for the last time, near 2 pi. So
# rho(t) is inflated there, over a few mean intervals, and R is right only
# away from both ends. Holding the phase at 0 where it is not defined
# (np.interp's default) aligns every neuron that has not fired yet, or has
# fired for the last time, and inflates rho(t) more.

n, nu, T = 1000, 10.0, 2.0
trains = [on_grid(poisson(nu, T, rng)) for _ in range(n)]
mon = spike_monitor(trains)
t_rec, rho_rec = kuramoto_profile_monitor(mon, DT, 0.0, T)
held = np.zeros(t_rec.size, dtype=complex)
for ts in trains:
    held += np.exp(2j * np.pi * np.interp(t_rec, ts, np.arange(ts.size)))
rho_held = np.abs(held) / n
R_inside = kuramoto_order_monitor(mon, DT, 0.4, T - 0.4)
R_whole = kuramoto_order_monitor(mon, DT, 0.0, T)
floor = np.sqrt(np.pi / (4 * n))
print(f"Poisson at {nu:g} Hz, {T:g} s: R in [0.4, 1.6) s = {R_inside:.4f}, "
      f"in [0, 2) s = {R_whole:.4f}, phase held at 0: {rho_held.mean():.4f}"
      f" (theory away from the ends {floor:.4f})")
# rho(t) changes on the time scale of an interval (0.1 s), so the 1.2 s
# window holds ~12 independent values of it: R_inside scatters by ~15%
assert abs(R_inside - floor) < 0.3 * floor
assert R_whole > 2 * R_inside and rho_held.mean() > R_whole


# --- 8. Wrapper on a dict like run_brunel's -------------------------------

T = 4.0
master = on_grid(poisson(20, T, rng))
result = fake_result([master] * 40,
                     [on_grid(poisson(20, T, rng)) for _ in range(100)], T)
R_E, R_I = kuramoto_order(result, t_start=1.0, t_end=T - 1.0)
assert np.isclose(R_E, 1) and abs(R_I - np.sqrt(np.pi / 400)) < 0.03
assert np.isclose(kuramoto_order(result)[0], 1)


# --- Figure ---------------------------------------------------------------

fig, ax = panels(4, width=2.0)
ax[0].loglog(N_values, indep, color='C3', lw=1,
             label=r'$\sqrt{\pi/4N}$')
ax[0].loglog(N_values, R_poisson, 'o', color='k', markersize=3,
             label='Poisson')
ax[0].loglog(N_values, R_regular, 's', color='C0', markersize=3,
             mfc='none', label='regular, random phases')
ax[0].set_xlabel('neurons N')
ax[0].set_ylabel('R')
ax[0].set_title('independent neurons')
legend(ax[0])

ax[1].plot(sigmas / P_JITTER, R_jitter_theory, color='C3', lw=1,
           label='theory')
ax[1].plot(sigmas / P_JITTER, R_jitter, 'o', color='k', markersize=3,
           label='measured')
ax[1].set_xlabel(r'jitter $\sigma$ / period')
ax[1].set_ylabel('R')
ax[1].set_title('jittered periodic copies')
legend(ax[1])

ax[2].plot(p_values, R_sparse_theory, color='C3', lw=1, label='theory')
ax[2].plot(p_values, R_sparse, 'o', color='k', markersize=3,
           label='measured')
ax[2].axhline(np.sqrt(np.pi / (4 * 300)), color='0.6', lw=0.6, ls=':')
ax[2].set_xlabel('fraction of cycles joined p')
ax[2].set_ylabel('R')
ax[2].set_title('sparse synchrony, 40 Hz')
legend(ax[2])

box = np.ones(200) / 200                    # 20 ms running mean, for display
ax[3].plot(t_rec, np.convolve(rho_held, box, 'same'), color='0.6', lw=0.8,
           label='phase held at 0')
ax[3].plot(t_rec, np.convolve(rho_rec, box, 'same'), color='k', lw=0.8,
           label='measured')
ax[3].axhline(floor, color='C3', lw=0.8, ls='--')
ax[3].set_yscale('log')
ax[3].set_xlabel('t (s)')
ax[3].set_ylabel(r'$\rho(t)$, 20 ms mean')
ax[3].set_title('Poisson at 10 Hz, N = 1000')
legend(ax[3])

style(ax)
save(fig, 'test_kuramoto')
