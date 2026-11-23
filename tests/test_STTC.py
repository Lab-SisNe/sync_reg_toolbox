# Tests of measures/STTC.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_STTC.py

import numpy as np

from helpers import COLORS, DT, fake_result, legend, panels, poisson, save, \
    shared_spikes, spike_monitor, style
from measures.STTC import coincidence_fraction, sttc, sttc_monitor, \
    sttc_pair, tiling_fraction

rng = np.random.default_rng(0)
T = 20.0                    # s
DELTA = 5e-3                # s


# --- 1. Definition --------------------------------------------------------

# tiles of +-delta around spikes, merged when they overlap, cut at the edges
assert np.isclose(tiling_fraction(np.array([0.5]), 0.1, 0, 1), 0.2)
assert np.isclose(tiling_fraction(np.array([0.5, 0.6]), 0.1, 0, 1), 0.3)
assert np.isclose(tiling_fraction(np.array([0.05]), 0.1, 0, 1), 0.15)
# coincident when at most delta apart
assert coincidence_fraction(np.array([0.1, 0.5]), np.array([0.105]),
                            0.01) == 0.5

# spikes exactly delta apart on the simulation grid (delta = 50 steps of
# DT) are coincident, with dt (whole steps) and without (rounding margin).
# Times are built as step * DT, as a simulator records them: 10050 * DT is
# 1.0050000000000001, and in floats 10050 * DT - 10000 * DT > 0.005
for t_a, t_b in [(1.0, 1.005), (10000 * DT, 10050 * DT)]:
    for dt in (None, DT):
        assert coincidence_fraction(np.array([t_a]), np.array([t_b]),
                                    DELTA, dt) == 1     # P_A
        assert coincidence_fraction(np.array([t_b]), np.array([t_a]),
                                    DELTA, dt) == 1     # P_B
# every spike of A has its partner in B exactly 50 steps later (counted)
# or 51 steps later (not counted); the spikes of A are 103 steps apart, so
# no other spike of B is within delta
steps = np.arange(0, round(T / DT) - 51, 103)
for dt in (None, DT):
    assert coincidence_fraction(steps * DT, (steps + 50) * DT, DELTA, dt) == 1
    assert coincidence_fraction(steps * DT, (steps + 51) * DT, DELTA, dt) == 0
# with dt, times off the grid are rejected
try:
    coincidence_fraction(np.array([1.00005]), np.array([1.0]), DELTA, DT)
    raise AssertionError("off-grid spike time accepted")
except ValueError:
    pass

x = poisson(20, T, rng)
assert np.isclose(sttc_pair(x, x, DELTA, 0, T), 1)

result = fake_result([poisson(20, 2, rng) for _ in range(5)],
                     [poisson(20, 2, rng) for _ in range(5)], t_end=2.0)
sttc_E, sttc_I = sttc(result, DELTA, n_pairs=10)
assert sttc_E.shape == (10,) and np.all(np.abs(sttc_E) <= 1)


# --- 2. Independent cells: STTC ~ 0 at any rate, coincidences do grow -----

rates = np.array([1, 5, 10, 20, 50, 100])
sttc_rate, p_rate = [], []
for nu in rates:
    pairs = [(poisson(nu, T, rng), poisson(nu, T, rng)) for _ in range(40)]
    sttc_rate.append(np.mean([sttc_pair(a, b, DELTA, 0, T) for a, b in pairs]))
    p_rate.append(np.mean([coincidence_fraction(a, b, DELTA) for a, b in pairs]))
    print(f"independent, {nu:3d} Hz: STTC = {sttc_rate[-1]:+.3f}, "
          f"P_A = {p_rate[-1]:.3f} (chance 1 - exp(-2 delta nu) = "
          f"{1 - np.exp(-2 * DELTA * nu):.3f})")
    assert abs(sttc_rate[-1]) < 0.03
    assert abs(p_rate[-1] - (1 - np.exp(-2 * DELTA * nu))) < 0.03


# --- 3. Shared spikes with 2 ms jitter: STTC grows with delta -------------

# STTC grows while delta still misses jittered copies of shared spikes, and
# levels off once delta covers the jitter (larger delta only adds chance
# coincidences, which the T terms remove)
deltas = np.array([0.5, 1, 2, 5, 10, 20, 50]) * 1e-3
cells = spike_monitor(shared_spikes(30, 20, 0.5, T, rng, jitter=2e-3))
sttc_delta = np.array([np.mean(sttc_monitor(cells, d, 0, T, n_pairs=40,
                                            seed=1)) for d in deltas])
print("shared spikes, jitter 2 ms: STTC", np.round(sttc_delta, 3))
assert np.all(np.diff(sttc_delta[deltas <= 5e-3]) > 0)
assert np.all(np.abs(sttc_delta[deltas >= 5e-3] - 0.4) < 0.1)


# --- 4. Anti-correlation: two clocks in antiphase -------------------------

# A fires at 0.05 + k * 0.1 s, B 50 ms later: no spike of A is within delta
# of B while delta <= 50 ms, so P = 0 and STTC = -(T_A + T_B) / 2
a = np.arange(0.05, T, 0.1)
b = a + 0.05
anti_deltas = np.array([1, 5, 10, 20, 30, 40]) * 1e-3
sttc_anti = [sttc_pair(a, b[b < T], d, 0, T) for d in anti_deltas]
theory_anti = [-(tiling_fraction(a, d, 0, T)
                 + tiling_fraction(b[b < T], d, 0, T)) / 2 for d in anti_deltas]
print("antiphase clocks: STTC", np.round(sttc_anti, 3))
assert np.allclose(sttc_anti, theory_anti)


# --- Figure ---------------------------------------------------------------

fig, ax = panels(3)
ax[0].semilogx(rates, sttc_rate, 'o-', color='k', markersize=3, label='STTC')
ax[0].semilogx(rates, p_rate, 'o-', color=COLORS[0], markersize=3,
               label=r'$P_A$ (raw coincidences)')
ax[0].set_xlabel(r'rate $\nu$ (Hz)')
ax[0].set_title('independent cells')
legend(ax[0])

ax[1].semilogx(deltas * 1e3, sttc_delta, 'o-', color='k', markersize=3)
ax[1].set_ylim(0, 1)
ax[1].set_xlabel(r'$\Delta$ (ms)')
ax[1].set_ylabel(r'$\mathrm{\overline{STTC}}$')
ax[1].set_title('c = 0.5, jitter 2 ms')

ax[2].plot(anti_deltas * 1e3, theory_anti, color='C3', lw=1,
           label=r'$-(T_A + T_B)/2$')
ax[2].plot(anti_deltas * 1e3, sttc_anti, 'o', color='k', markersize=3,
           label='measured')
ax[2].set_xlabel(r'$\Delta$ (ms)')
ax[2].set_ylabel('STTC')
ax[2].set_title('clocks in antiphase')
legend(ax[2])

style(ax)
save(fig, 'test_STTC')
