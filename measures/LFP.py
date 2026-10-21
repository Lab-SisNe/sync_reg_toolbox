# Returns an LFP proxy of the network: the weighted average of the
# excitatory and inhibitory synaptic currents into a sample of neurons, or
# the population rate smoothed with a Gaussian kernel

"""
LFP proxy - user tutorial
=========================

Synaptic-current proxy (main definition):

    L(t) = 1/N_s sum_{i=1}^{N_s} [ w_E I_{E,i}(t) + w_I I_{I,i}(t) ]

over a random sample of N_s neurons of the network.

Synaptic currents in the Brunel model: synapses are delta pulses (each
presynaptic spike makes v jump by J, or by -g J for inhibition, after the
delay D), so the current into neuron i is a train of pulses

    I_{E,i}(t) =  J   sum_k delta(t - t_k - D)   over its E inputs,
    I_{I,i}(t) = -g J sum_k delta(t - t_k - D)   over its I inputs.

Binned at the simulation step dt this is J x (input spikes arriving in the
step) / dt, in mV/ms. The currents are rebuilt exactly from the recorded
spikes and the connectivity, so the simulation itself is unchanged. The
external Poisson drive is not included: it is not recorded, and it is
independent across neurons (it adds a constant mean and noise that
averages out over the sample).

Weights (the currents already carry their coupling strength and sign):
    w_E = 1,  w_I = 1        net synaptic input, E - |I| (default)
    w_E = 1,  w_I = -1       sum of absolute currents, |E| + |I|
    w_E = 1/J, w_I = -1/(gJ) unweighted count of input spikes per second

Gaussian-rate proxy (simpler alternative): the whole-network firing rate
convolved with a Gaussian kernel of width sigma.


Usage
-----
    import numpy as np
    from network.run_brunel import run_brunel
    from measures.LFP import lfp_proxy, lfp_rate_proxy, synaptic_currents

    result = run_brunel()

    L, dt = lfp_proxy(result, n_sample=1000, seed=0)       # w_E = w_I = 1
    L_abs, dt = lfp_proxy(result, w_E=1, w_I=-1, n_sample=1000, seed=0)
    I_E, I_I, dt = synaptic_currents(result, n_sample=1000, seed=0)
    L_rate, dt = lfp_rate_proxy(result, sigma=1e-3)        # 1 ms kernel

    t = np.arange(len(L)) * dt                 # time axis (s)

All proxies are sampled every dt (the simulation step) from t = 0, the
format expected by measures.PLV.plv_monitor, so an LFP proxy can be used as
the population signal of the spike-derived PLV:

    from measures.PLV import network_spikes, plv_monitor

    n_neurons = result['NE'] + result['NI']
    plv_i = plv_monitor(network_spikes(result), n_neurons, L, dt,
                        t_start=0.2, t_end=2.0, freq_band=(80, 140))

Use the same seed to compare weights on the same sample of neurons. Discard
the initial transient (e.g. t < 0.2 s) before analysing L(t).
"""

import numpy as np
from brian2 import Hz, mV, second
from scipy.ndimage import gaussian_filter1d


def arriving_input(spike_monitor, synapses, targets, delay, dt, n_steps):
    """Number of input spikes arriving in each time step at the neurons in
    targets, through the given Synapses (spike times shifted by delay).
    """
    pre = np.asarray(synapses.i)
    post = np.asarray(synapses.j)
    # synapses from each presynaptic neuron onto the sample
    out_degree = np.bincount(pre[np.isin(post, targets)],
                             minlength=synapses.source.N)

    idx = np.asarray(spike_monitor.i)
    k = np.round((np.asarray(spike_monitor.t / second) + delay) / dt)
    k = k.astype(int)
    keep = k < n_steps
    return np.bincount(k[keep], weights=out_degree[idx[keep]],
                       minlength=n_steps)


def synaptic_currents(result, n_sample=1000, seed=None):
    """Average E and I synaptic currents (mV/ms) into a random sample of
    n_sample neurons (None = all), from the dict returned by run_brunel:

        I_E(t) = 1/N_s sum_i I_{E,i}(t),   I_I(t) = 1/N_s sum_i I_{I,i}(t)

    I_I is negative (hyperpolarizing). Returns (I_E, I_I, dt), sampled
    every dt seconds from t = 0.
    """
    N = result['NE'] + result['NI']
    if n_sample is None:
        targets = np.arange(N)
    else:
        rng = np.random.default_rng(seed)
        targets = rng.choice(N, size=n_sample, replace=False)

    dt = float(result['rateE'].clock.dt / second)
    n_steps = len(result['rateE'].t)
    delay = float(result['D'] / second)
    J = float(result['J'] / mV)

    n_E = arriving_input(result['spE'], result['S_E'], targets, delay, dt,
                         n_steps)
    n_I = arriving_input(result['spI'], result['S_I'], targets, delay, dt,
                         n_steps)
    # pulse of J (mV) per arriving spike, spread over one step (ms)
    dt_ms = dt * 1e3
    I_E = J * n_E / dt_ms / len(targets)
    I_I = -result['g'] * J * n_I / dt_ms / len(targets)
    return I_E, I_I, dt


def lfp_proxy(result, w_E=1.0, w_I=1.0, n_sample=1000, seed=None):
    """L(t) = 1/N_s sum_i [w_E I_{E,i}(t) + w_I I_{I,i}(t)] over a random
    sample of n_sample neurons (None = all), from the dict returned by
    run_brunel. Returns (L, dt), L in mV/ms sampled every dt seconds.
    """
    I_E, I_I, dt = synaptic_currents(result, n_sample, seed)
    return w_E * I_E + w_I * I_I, dt


def lfp_rate_proxy(result, sigma):
    """Whole-network firing rate (Hz) convolved with a Gaussian kernel of
    standard deviation sigma (s), from the dict returned by run_brunel.
    Returns (L, dt).
    """
    NE, NI = result['NE'], result['NI']
    r_E = np.asarray(result['rateE'].rate / Hz)
    r_I = np.asarray(result['rateI'].rate / Hz)
    dt = float(result['rateE'].clock.dt / second)
    rate = (NE * r_E + NI * r_I) / (NE + NI)
    return gaussian_filter1d(rate, sigma / dt), dt
