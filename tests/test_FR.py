# Tests of measures/FR.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_FR.py

import numpy as np

from helpers import fake_result, legend, panels, poisson, raster, save, \
    spike_monitor, style
from measures.FR import firing_rate, mean_rate_monitor, neuron_rates_monitor

rng = np.random.default_rng(0)


# --- 1. Exact counts: nu_i = n_i / T, silent cells count as 0 --------------

counts = [0, 5, 37, 100]
trains = [rng.uniform(0, 10, n) for n in counts]
monitor = spike_monitor(trains)
assert np.allclose(neuron_rates_monitor(monitor, 4, 0, 10), np.array(counts) / 10)
assert np.isclose(mean_rate_monitor(monitor, 4, 0, 10), np.mean(counts) / 10)

# only spikes in [t_start, t_end) count
monitor = spike_monitor([np.array([0.5, 1.0, 1.5, 2.0])])
assert np.isclose(neuron_rates_monitor(monitor, 1, 1.0, 2.0)[0], 2 / 1.0)

# firing_rate takes the dict returned by run_brunel
result = fake_result([np.array([0.1, 0.2])], [np.array([0.3])], t_end=1.0)
assert np.allclose(firing_rate(result), (2.0, 1.0))


# --- 2. Poisson cells: the estimate scatters by sqrt(nu / T) --------------

T = 10.0
true_rates = rng.uniform(1, 50, 300)
trains = [poisson(nu, T, rng) for nu in true_rates]
estimated = neuron_rates_monitor(spike_monitor(trains), len(trains), 0, T)
z = (estimated - true_rates) / np.sqrt(true_rates / T)
print(f"Poisson cells: (estimate - true) / sqrt(nu/T) has std {z.std():.2f} "
      f"(expected 1)")
assert abs(z.std() - 1) < 0.15

# relative error of nu = 10 Hz shrinks as 1/sqrt(nu T)
durations = np.array([0.5, 1, 2, 5, 10, 20, 50])
rel_error = [np.std([neuron_rates_monitor(spike_monitor([poisson(10, d, rng)]),
                                          1, 0, d)[0] for _ in range(300)]) / 10
             for d in durations]
assert np.allclose(rel_error, 1 / np.sqrt(10 * durations), rtol=0.2)


# --- Figure ---------------------------------------------------------------

fig, ax = panels(3)
order = np.argsort(true_rates)[::15]
raster(ax[0], [trains[k] for k in order])
ax[0].set_xlim(0, 1000)
ax[0].set_xlabel('t (ms)')
ax[0].set_ylabel('# neuron (by rate)')

ax[1].plot(true_rates, estimated, 'o', color='k', markersize=1.5)
nu = np.linspace(0, 50, 100)
ax[1].fill_between(nu, nu - 2 * np.sqrt(nu / T), nu + 2 * np.sqrt(nu / T),
                   color='0.85', lw=0, label=r'$\pm 2\sqrt{\nu/T}$')
ax[1].plot(nu, nu, color='C3', lw=1)
legend(ax[1])
ax[1].set_xlabel(r'true $\nu$ (Hz)')
ax[1].set_ylabel(r'$\nu_i = n_i / T$ (Hz)')

ax[2].loglog(durations, rel_error, 'o', color='k', markersize=3)
ax[2].loglog(durations, 1 / np.sqrt(10 * durations), color='C3', lw=1,
             label=r'$1/\sqrt{\nu T}$')
ax[2].set_xlabel('T (s)')
ax[2].set_ylabel(r'std($\nu_i$) / $\nu$')
legend(ax[2])

style(ax)
save(fig, 'test_FR')
