# Tests of measures/PLV.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_PLV.py

import numpy as np

from helpers import DT, fake_result, legend, on_grid, panels, poisson, save, \
    spike_monitor, style
from measures.PLV import (instantaneous_phase, network_spikes, plv,
                          plv_monitor, plv_signal_pair, plv_signals,
                          plv_spikes, population_signal, spike_phases)

rng = np.random.default_rng(0)
F = 40.0                    # Hz, rhythm
BAND = (30, 50)             # Hz
T = 20.0                    # s
t = np.arange(int(T / DT)) * DT


# --- 1. The formula: length of the average arrow --------------------------

assert np.isclose(plv_spikes([0.5, 0.5, 0.5]), 1)       # aligned
assert np.isclose(plv_spikes([0, np.pi]), 0, atol=1e-12)  # opposite
assert np.isclose(plv_spikes([0, np.pi / 2]), np.sqrt(2) / 2)
assert np.isclose(plv_spikes([1.3]), 1)                 # a single spike
assert np.isnan(plv_spikes([]))


# --- 2. Phase of a rhythm: peaks at 0, troughs at +-pi --------------------

y = 5 + np.cos(2 * np.pi * F * t[:20000])               # offset, like a rate
peaks = np.arange(10, 70) / F
for band in (None, BAND):
    phase = instantaneous_phase(y, 1 / DT, band)
    assert np.allclose(spike_phases(peaks, phase, DT), 0, atol=0.05)
    assert np.allclose(np.abs(spike_phases(peaks + 0.5 / F, phase, DT)),
                       np.pi, atol=0.05)
for bad in [(0, 50), (50, 30), (30, 0.5 / DT)]:
    try:
        instantaneous_phase(y, 1 / DT, bad)
        raise AssertionError(f"band {bad} should raise ValueError")
    except ValueError:
        pass


# --- 3. Spikes at the peaks with jitter sigma: PLV = exp(-(2 pi F sigma)^2/2)

population = np.cos(2 * np.pi * F * t)                  # population signal
cycles = np.arange(1, T * F) / F
sigmas = np.array([0, 1, 2, 3, 4, 6]) * 1e-3
plv_jitter = []
for sigma in sigmas:
    trains = [on_grid(c + sigma * rng.standard_normal(c.size))
              for c in (cycles[rng.random(cycles.size) < 0.5]
                        for _ in range(20))]
    trains = [ts[(ts >= 0) & (ts < T)] for ts in trains]
    values = plv_monitor(spike_monitor(trains), 20, population, DT, 0, T, BAND)
    plv_jitter.append(values.mean())
theory_jitter = np.exp(-(2 * np.pi * F * sigmas) ** 2 / 2)
print("PLV vs jitter:", np.round(plv_jitter, 3), " theory:",
      np.round(theory_jitter, 3))
assert np.allclose(plv_jitter, theory_jitter, atol=0.05)


# --- 4. Random spikes: PLV is not 0 but ~ sqrt(pi / (4 M)) ----------------

M = np.array([5, 10, 20, 50, 100, 300])
plv_chance = []
for m in M:
    trains = [np.sort(on_grid(rng.uniform(0, T, m))) for _ in range(200)]
    plv_chance.append(plv_monitor(spike_monitor(trains), 200, population, DT,
                                  0, T, BAND).mean())
print("random spikes, M =", M, ": PLV =", np.round(plv_chance, 3))
assert np.allclose(plv_chance, np.sqrt(np.pi / (4 * M)), rtol=0.15)


# --- 5. Continuous PLV: constant lag -> 1, frequency mismatch -> |sinc| ---

t2 = t[:20000]                                          # 2 s
x = np.sin(2 * np.pi * F * t2)
lagged = np.sin(2 * np.pi * F * t2 + 1.2)
assert plv_signal_pair(x, lagged, 1 / DT) > 0.999        # no filter: exact
assert plv_signal_pair(x, lagged, 1 / DT, BAND) > 0.99   # filter edge effects
mismatch = np.linspace(0, 2, 21)                        # Hz
plv_mismatch = [plv_signal_pair(x, np.sin(2 * np.pi * (F + d) * t2), 1 / DT,
                                BAND) for d in mismatch]
theory_mismatch = np.abs(np.sinc(mismatch * 2.0))       # sin(pi d T)/(pi d T)
assert np.allclose(plv_mismatch, theory_mismatch, atol=0.03)
noise = rng.standard_normal((10, 20000))
assert plv_signals(noise, 1 / DT, BAND, n_pairs=50, seed=1).mean() < 0.3


# --- 6. Wrappers on a dict like run_brunel's ------------------------------

locked = [on_grid(cycles[rng.random(cycles.size) < 0.5]) for _ in range(40)]
result = fake_result(locked[:30], locked[30:], T)
y_net, dt = population_signal(result)
assert len(y_net) == len(t) and np.asarray(network_spikes(result).i).max() == 39
plv_i = plv(result, BAND)
assert plv_i.shape == (40,) and plv_i.mean() > 0.95


# --- Figure ---------------------------------------------------------------

fig, ax = panels(3)
s_line = np.linspace(0, 6e-3, 100)
ax[0].plot(s_line * 1e3, np.exp(-(2 * np.pi * F * s_line) ** 2 / 2),
           color='C3', lw=1, label=r'$e^{-(2\pi f\sigma)^2/2}$')
ax[0].plot(sigmas * 1e3, plv_jitter, 'o', color='k', markersize=3,
           label='measured')
ax[0].set_xlabel(r'spike jitter $\sigma$ (ms)')
ax[0].set_ylabel(r'$\overline{\mathrm{PLV}_i}$')
ax[0].set_title('spikes at the 40 Hz peaks')
legend(ax[0])

m_line = np.logspace(0.6, 2.6, 50)
ax[1].loglog(m_line, np.sqrt(np.pi / (4 * m_line)), color='C3', lw=1,
             label=r'$\sqrt{\pi / 4M}$')
ax[1].loglog(M, plv_chance, 'o', color='k', markersize=3, label='measured')
ax[1].set_xlabel('spikes per neuron M')
ax[1].set_ylabel(r'$\overline{\mathrm{PLV}_i}$')
ax[1].set_title('random spikes')
legend(ax[1])

d_line = np.linspace(0, 2, 200)
ax[2].plot(d_line, np.abs(np.sinc(d_line * 2.0)), color='C3', lw=1,
           label=r'$|\mathrm{sinc}(\Delta f\, T)|$')
ax[2].plot(mismatch, plv_mismatch, 'o', color='k', markersize=3,
           label='measured')
ax[2].set_xlabel(r'frequency mismatch $\Delta f$ (Hz)')
ax[2].set_ylabel('PLV')
ax[2].set_title('two sines, T = 2 s')
legend(ax[2])

style(ax)
save(fig, 'test_PLV')
