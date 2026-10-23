# Returns LFP proxies of the network: the E and I population spike trains
# filtered by exponential kernels (phenomenological proxy), the weighted
# average of the synaptic currents into a sample of neurons, or the
# population rate smoothed with a Gaussian kernel

"""
LFP proxies - user guide
========================

Metric
    Continuous population signals that stand in for a local field potential
    in a point-neuron network (not an extracellular voltage):
    - phenomenological proxy (filtered population spikes): the normalized
      population spike trains s_X(t) = 1/N_X sum_j s_j(t), X in {E, I},
      convolved with causal exponential kernels of unit area,
          k_X(t) = exp(-t/tau_X) Theta(t) / tau_X,   S_X = s_X * k_X,
          L(t) = w_E S_E(t) + w_I S_I(t);
    - synaptic-current proxy: the E and I synaptic currents received by a
      random sample of N_s neurons,
          L_syn(t) = 1/N_s sum_i [w_E I_E,i(t) + w_I I_I,i(t)],
      rebuilt exactly from the spikes and the connectivity (delta synapses:
      pulses of J and -gJ; exponential synapses: currents decaying with
      tau_syn_E, tau_syn_I), in mV/ms, I_I negative;
    - Gaussian-smoothed whole-network rate.

Functions
    filtered_population_activity(spike_monitor, n_neurons, tau, dt, t_end)
        S_X (Hz) of the neurons of a SpikeMonitor
    phenomenological_lfp(result, tau_E=5e-3, tau_I=10e-3, w_E=1.0, w_I=0.5)
        (L, S_E, S_I, dt) from the dict returned by run_brunel
    synaptic_currents(result, n_sample=1000, seed=None)
        (I_E, I_I, dt), sample averages, from run_brunel's dict
    lfp_proxy(result, w_E=1.0, w_I=1.0, n_sample=1000, seed=None)
        (L_syn, dt) from run_brunel's dict
    lfp_rate_proxy(result, sigma)
        (rate smoothed with a Gaussian of width sigma, dt)
    arriving_input(spike_monitor, synapses, targets, delay, dt, n_steps)
        input spikes arriving at the neurons in targets at each step

Example
    from measures.LFP import phenomenological_lfp, lfp_proxy
    L, S_E, S_I, dt = phenomenological_lfp(result, tau_E=5e-3, tau_I=10e-3,
                                           w_E=1.0, w_I=0.5)
    L_syn, dt = lfp_proxy(result, w_E=1, w_I=-1, n_sample=1000, seed=0)

Notes
    Times in seconds. All proxies are sampled every dt (the simulation
    step) from t = 0, the format used by PLV.plv_monitor. tau_X, w_X (and
    N_s) must be reported. Weights for the current proxy: w_E = w_I = 1
    gives the net input E - |I|, w_I = -1 gives |E| + |I|. The external
    Poisson drive is not included in the currents. An LFP proxy built from
    the population rate is coherent with that rate by construction.
"""

import numpy as np
from brian2 import Hz, mV, second
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter


def filtered_population_activity(spike_monitor, n_neurons, tau, dt, t_end):
    """S_X(t) = 1/N_X sum_j sum_k k_X(t - t_j^k), with the unit-area kernel
    k_X(t) = exp(-t/tau) / tau for t >= 0, sampled at t = 0, dt, 2 dt, ...
    up to t_end (seconds). tau in seconds; S_X in Hz.

    Exact at the sample times: a spike at t_s contributes
    exp(-(t - t_s)/tau) / tau to every sample t >= t_s.
    """
    n_steps = int(round(t_end / dt))
    t = np.asarray(spike_monitor.t / second)
    # first sample at or after each spike (rounding guards spikes on the grid)
    k = np.ceil(np.round(t / dt, 6)).astype(int)
    keep = k < n_steps
    weight = np.exp(-(k[keep] * dt - t[keep]) / tau)
    jumps = np.bincount(k[keep], weights=weight, minlength=n_steps)
    # S[k] = exp(-dt/tau) S[k-1] + jumps[k] / (N tau)
    return lfilter([1], [1, -np.exp(-dt / tau)], jumps / (n_neurons * tau))


def phenomenological_lfp(result, tau_E=5e-3, tau_I=10e-3, w_E=1.0, w_I=0.5):
    """L(t) = w_E S_E(t) + w_I S_I(t), with S_E and S_I the E and I
    population spike trains filtered by exponential kernels with time
    constants tau_E and tau_I (seconds), from the dict returned by
    run_brunel. Returns (L, S_E, S_I, dt), sampled every dt (the
    simulation step) from t = 0, in Hz.
    """
    dt = float(result['rateE'].clock.dt / second)
    t_end = len(result['rateE'].t) * dt
    S_E = filtered_population_activity(result['spE'], result['NE'], tau_E,
                                       dt, t_end)
    S_I = filtered_population_activity(result['spI'], result['NI'], tau_I,
                                       dt, t_end)
    return w_E * S_E + w_I * S_I, S_E, S_I, dt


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
    dt_ms = dt * 1e3
    if result.get('synapse', 'delta') == 'delta':
        # pulse of J (mV) per arriving spike, spread over one step (ms)
        I_E = J * n_E / dt_ms
        I_I = -result['g'] * J * n_I / dt_ms
    else:
        # each arriving spike adds J / tau, then the current decays by
        # exp(-dt / tau) per step: I[k] = decay * I[k-1] + jump[k]
        tau_E = float(result['tau_syn_E'] / second) * 1e3       # ms
        tau_I = float(result['tau_syn_I'] / second) * 1e3
        I_E = lfilter([1], [1, -np.exp(-dt_ms / tau_E)], J * n_E / tau_E)
        I_I = lfilter([1], [1, -np.exp(-dt_ms / tau_I)],
                      -result['g'] * J * n_I / tau_I)
    return I_E / len(targets), I_I / len(targets), dt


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
