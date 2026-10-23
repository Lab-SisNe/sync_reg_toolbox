# Tests of measures/victor_purpura.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_victor_purpura.py

import numpy as np

from helpers import COLORS, fake_result, legend, on_grid, panels, poisson, \
    save, style
from measures.victor_purpura import victor_purpura, victor_purpura_pair

rng = np.random.default_rng(0)
T = 2.0                     # s
RATE = 20.0                 # Hz


# --- 1. Cheapest edit from one train to the other -------------------------

assert np.isclose(victor_purpura_pair([0.1], [0.15], q=10), 0.5)   # shift
assert victor_purpura_pair([0.1], [0.15], q=50) == 2    # shift 2.5 > 1 + 1
assert np.isclose(victor_purpura_pair([0.1, 0.5], [0.12], q=10), 1.2)
assert victor_purpura_pair([], [0.1, 0.2], q=10) == 2   # insert both

a, b = on_grid(poisson(RATE, T, rng)), on_grid(poisson(RATE, T, rng))
assert victor_purpura_pair(a, a, 100) == 0
assert victor_purpura_pair(a, b, q=0) == abs(len(a) - len(b))
assert victor_purpura_pair(a, b, q=1e9) == (len(a) + len(b)
                                            - 2 * len(np.intersect1d(a, b)))
assert np.isclose(victor_purpura_pair(a, b, 100), victor_purpura_pair(b, a, 100))

result = fake_result([on_grid(poisson(RATE, 1, rng)) for _ in range(5)],
                     [on_grid(poisson(RATE, 1, rng)) for _ in range(5)], 1.0)
d_E, d_I = victor_purpura(result, q=100, n_pairs=10)
assert d_E.shape == (10,) and np.all(d_E >= 0)


# --- 2. The fast recursion against the full dynamic-programming table -----

def victor_purpura_table(x, y, q):
    G = np.zeros((len(x) + 1, len(y) + 1))
    G[:, 0] = np.arange(len(x) + 1)
    G[0, :] = np.arange(len(y) + 1)
    for i in range(1, len(x) + 1):
        for j in range(1, len(y) + 1):
            G[i, j] = min(G[i - 1, j] + 1, G[i, j - 1] + 1,
                          G[i - 1, j - 1] + q * abs(x[i - 1] - y[j - 1]))
    return G[-1, -1]


worst = max(abs(victor_purpura_pair(x, y, q) - victor_purpura_table(x, y, q))
            for x, y, q in ((poisson(RATE, 0.5, rng), poisson(RATE, 0.5, rng),
                             10 ** rng.uniform(0, 3)) for _ in range(100)))
print(f"recursion vs full table: max difference {worst:.1e}")
assert worst < 1e-12


# --- 3. q sets the time scale: from |n_A - n_B| (q = 0) to n_A + n_B -----

Q = np.logspace(-1, 4, 40)                        # 1/s
d_q = [victor_purpura_pair(a, b, q) for q in Q]
assert np.isclose(d_q[0], abs(len(a) - len(b)), atol=1)
assert d_q[-1] == len(a) + len(b)

# a train against jittered copies of itself: distance grows with jitter
sigmas = np.array([0, 1, 2, 5, 10, 20, 50]) * 1e-3
d_jitter = {}
for q, color in zip([10, 100, 1000], COLORS):
    d_jitter[q] = [np.mean([victor_purpura_pair(a, on_grid(a + s * rng.standard_normal(a.size)), q)
                            for _ in range(5)]) for s in sigmas]
    assert d_jitter[q][0] == 0 and np.all(np.diff(d_jitter[q]) >= -1)


# --- Figure ---------------------------------------------------------------

fig, ax = panels(2)
ax[0].semilogx(Q, d_q, color='k', lw=1)
ax[0].axhline(abs(len(a) - len(b)), color='C3', ls='--', lw=1,
              label=r'$|n_A - n_B|$')
ax[0].axhline(len(a) + len(b), color='C0', ls='--', lw=1,
              label=r'$n_A + n_B$')
ax[0].set_xlabel('q (1/s)')
ax[0].set_ylabel(r'$d_{VP}$')
ax[0].set_title('two independent trains')
legend(ax[0])

for (q, d), color in zip(d_jitter.items(), COLORS):
    ax[1].plot(sigmas * 1e3, d, 'o-', color=color, markersize=3,
               label=f'q = {q} 1/s')
ax[1].set_xlabel('jitter (ms)')
ax[1].set_ylabel(r'$d_{VP}$')
ax[1].set_title('train vs jittered copy')
legend(ax[1])

style(ax)
save(fig, 'test_victor_purpura')
