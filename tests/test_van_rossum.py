# Tests of measures/van_rossum.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_van_rossum.py

import numpy as np

from helpers import COLORS, fake_result, legend, on_grid, panels, poisson, \
    save, style
from measures.van_rossum import filtered_train, van_rossum, van_rossum_pair

rng = np.random.default_rng(0)
T = 2.0                     # s
RATE = 20.0                 # Hz
TAU = 0.01                  # s


# --- 1. Exact values ------------------------------------------------------

# (1/tau) int exp(-2t/tau) dt = 1/2: one spike against nothing -> sqrt(1/2)
assert np.isclose(van_rossum_pair([0.1], [], TAU, np.inf), np.sqrt(0.5))
# two single spikes delta apart -> sqrt(1 - exp(-delta/tau))
deltas = np.linspace(0, 0.05, 26)
d_two = [van_rossum_pair([0.1], [0.1 + d], TAU, np.inf) for d in deltas]
assert np.allclose(d_two, np.sqrt(1 - np.exp(-deltas / TAU)))

a, b = on_grid(poisson(RATE, T, rng)), on_grid(poisson(RATE, T, rng))
assert van_rossum_pair(a, a, TAU, T) == 0
assert np.isclose(van_rossum_pair(a, b, TAU, T), van_rossum_pair(b, a, TAU, T))

result = fake_result([on_grid(poisson(RATE, 1, rng)) for _ in range(5)],
                     [on_grid(poisson(RATE, 1, rng)) for _ in range(5)], 1.0)
d_E, d_I = van_rossum(result, TAU, n_pairs=10)
assert d_E.shape == (10,) and np.all(d_E >= 0)


# --- 2. The closed form against the integral on a fine time grid ---------

def van_rossum_grid(x, y, tau, t_end, dt=2e-5):
    t = np.arange(dt / 2, t_end, dt)
    diff = filtered_train(x, tau, t) - filtered_train(y, tau, t)
    return np.sqrt(np.sum(diff ** 2) * dt / tau)


worst = max(abs(van_rossum_pair(a, b, tau, T) - van_rossum_grid(a, b, tau, T))
            / van_rossum_pair(a, b, tau, T)
            for tau in [0.001, 0.003, 0.01, 0.03, 0.1])
print(f"closed form vs grid integral: max relative difference {worst:.1e}")
assert worst < 1e-4


# --- 3. tau sets the time scale -------------------------------------------

# independent trains: d^2 -> (n_A + n_B)/2 for tau -> 0 (the filtered
# spikes do not overlap), and d -> |n_A - n_B| / sqrt(2) for tau >> T (the
# trains look like n_A and n_B spikes at the same time: only counts matter)
taus = np.logspace(-4, 2, 30)
d_tau = [van_rossum_pair(a, b, tau, np.inf) for tau in taus]
assert np.isclose(d_tau[0] ** 2, (len(a) + len(b)) / 2, rtol=0.02)
assert np.isclose(d_tau[-1], abs(len(a) - len(b)) / np.sqrt(2), rtol=0.02)

sigmas = np.array([0, 1, 2, 5, 10, 20, 50]) * 1e-3
d_jitter = {}
for tau in [0.002, 0.01, 0.05]:
    d_jitter[tau] = [np.mean([van_rossum_pair(
        a, on_grid(a + s * rng.standard_normal(a.size)), tau, np.inf)
        for _ in range(5)]) for s in sigmas]
    assert d_jitter[tau][0] == 0


# --- Figure ---------------------------------------------------------------

fig, ax = panels(3)
ax[0].plot(deltas * 1e3, np.sqrt(1 - np.exp(-deltas / TAU)), color='C3',
           lw=1, label=r'$\sqrt{1 - e^{-\delta/\tau}}$')
ax[0].plot(deltas * 1e3, d_two, 'o', color='k', markersize=2,
           label='measured')
ax[0].set_xlabel(r'spike distance $\delta$ (ms)')
ax[0].set_ylabel(r'$d_{vR}$')
ax[0].set_title(r'two spikes, $\tau$ = 10 ms')
legend(ax[0])

ax[1].semilogx(taus * 1e3, d_tau, color='k', lw=1)
ax[1].axhline(np.sqrt((len(a) + len(b)) / 2), color='C3', ls='--', lw=1,
              label=r'$\sqrt{(n_A + n_B)/2}$')
ax[1].axhline(abs(len(a) - len(b)) / np.sqrt(2), color='C0', ls='--', lw=1,
              label=r'$|n_A - n_B| / \sqrt{2}$')
ax[1].set_xlabel(r'$\tau$ (ms)')
ax[1].set_ylabel(r'$d_{vR}$')
ax[1].set_title('two independent trains')
legend(ax[1])

for (tau, d), color in zip(d_jitter.items(), COLORS):
    ax[2].plot(sigmas * 1e3, d, 'o-', color=color, markersize=3,
               label=rf'$\tau$ = {tau * 1e3:g} ms')
ax[2].set_xlabel('jitter (ms)')
ax[2].set_ylabel(r'$d_{vR}$')
ax[2].set_title('train vs jittered copy')
legend(ax[2])

style(ax)
save(fig, 'test_van_rossum')
