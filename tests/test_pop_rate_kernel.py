# Tests of measures/pop_rate_kernel.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_pop_rate_kernel.py

import numpy as np

from helpers import COLORS, DT, fake_result, legend, modulated_poisson, \
    on_grid, panels, poisson, save, spike_monitor, style
from measures.pop_rate_kernel import kernel_rate, kernel_rate_monitor

rng = np.random.default_rng(0)
N = 200                     # cells
RATE = 20.0                 # Hz
T = 10.0                    # s


# --- 1. One spike gives the Gaussian kernel, which has unit area ----------

h = 2e-3
t_n, r = kernel_rate_monitor(spike_monitor([np.array([0.05])]), 1, h, 0, 0.1)
assert np.isclose(r.max(), 1 / (np.sqrt(2 * np.pi) * h))
assert np.isclose(t_n[np.argmax(r)], 0.05)
assert np.isclose(r.sum() * DT, 1, atol=1e-4)

result = fake_result([on_grid(poisson(RATE, 1, rng)) for _ in range(5)],
                     [on_grid(poisson(RATE, 1, rng)) for _ in range(5)], 1.0)
t_n, r_E, r_I = kernel_rate(result, h)
assert len(t_n) == len(r_E) == len(r_I) == 10000


# --- 2. A rhythm of frequency f is damped by exp(-(2 pi f h)^2 / 2) -------

# rates RATE (1 + m cos(2 pi f t)): the expected r_h(t) is
# RATE (1 + m exp(-(2 pi f h)^2 / 2) cos(2 pi f t))
m, f = 0.8, 20.0
cells = spike_monitor([on_grid(modulated_poisson(RATE, m, f, T, rng))
                       for _ in range(N)])
H = np.array([0.5, 1, 2, 5, 10, 20]) * 1e-3
depth = []
for h in H:
    t_n, r = kernel_rate_monitor(cells, N, h, 0, T)
    inside = (t_n > 4 * h) & (t_n < T - 4 * h)     # away from the edges
    # modulation depth: projection of r on cos and sin of the rhythm
    c = 2 * np.mean(r[inside] * np.cos(2 * np.pi * f * t_n[inside]))
    s = 2 * np.mean(r[inside] * np.sin(2 * np.pi * f * t_n[inside]))
    depth.append(np.hypot(c, s) / r[inside].mean())
    assert abs(r[inside].mean() / RATE - 1) < 0.02     # unit area: mean kept
damping = m * np.exp(-(2 * np.pi * f * H) ** 2 / 2)
print("modulation depth:", np.round(depth, 3), " theory:", np.round(damping, 3))
assert np.allclose(depth, damping, atol=0.03)

shown = {h: kernel_rate_monitor(cells, N, h, 0, 0.3) for h in (1e-3, 10e-3)}


# --- Figure ---------------------------------------------------------------

fig, ax = panels(2)
t = np.linspace(0, 0.3, 300)
ax[0].plot(t * 1e3, RATE * (1 + m * np.cos(2 * np.pi * f * t)), color='C3',
           lw=1, label='true rate')
for (h, (t_n, r)), color in zip(shown.items(), (COLORS[0], 'k')):
    ax[0].plot(t_n * 1e3, r, color=color, lw=1, label=f'h = {h * 1e3:g} ms')
ax[0].set_xlim(50, 250)
ax[0].set_xlabel('t (ms)')
ax[0].set_ylabel(r'$r_h$ (Hz)')
legend(ax[0])

h_line = np.logspace(-4, -1.5, 100)
ax[1].semilogx(h_line * 1e3, m * np.exp(-(2 * np.pi * f * h_line) ** 2 / 2),
               color='C3', lw=1, label=r'$m\,e^{-(2\pi f h)^2/2}$')
ax[1].semilogx(H * 1e3, depth, 'o', color='k', markersize=3,
               label='measured')
ax[1].set_xlabel('h (ms)')
ax[1].set_ylabel('modulation depth')
ax[1].set_title(f'{f:g} Hz rhythm, m = {m}')
legend(ax[1])

style(ax)
save(fig, 'test_pop_rate_kernel')
