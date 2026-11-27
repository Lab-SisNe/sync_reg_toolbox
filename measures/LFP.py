# Returns LFP proxies of a network: the E and I population spike trains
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
      rebuilt exactly from the spikes and the connectivity of a network
      with delta synapses (pulses of J and -gJ after a delay D), in mV/ms,
      I_I negative;
    - Gaussian-smoothed population rate.

Functions
    filtered_population_activity(trains, tau, dt, t_end)
        S_X (Hz) of a population
    phenomenological_lfp(trains_E, trains_I, dt, t_end, tau_E=5e-3,
                         tau_I=10e-3, w_E=1.0, w_I=0.5)
        (L, S_E, S_I)
    arriving_input(trains, synapses, targets, delay, dt, n_steps)
        input spikes arriving at the neurons in targets at each step
    synaptic_currents(trains_E, trains_I, synapses_E, synapses_I, J, g,
                      delay, dt, t_end, n_sample=1000, seed=None)
        (I_E, I_I), averages over a sample of neurons
    lfp_proxy(trains_E, trains_I, synapses_E, synapses_I, J, g, delay, dt,
              t_end, w_E=1.0, w_I=1.0, n_sample=1000, seed=None)
        L_syn
    lfp_rate_proxy(rate, dt, sigma)
        a rate signal smoothed with a Gaussian of width sigma

Example
    from measures.LFP import phenomenological_lfp, lfp_proxy
    L, S_E, S_I = phenomenological_lfp(trains_E, trains_I, dt=1e-4,
                                       t_end=2.0, w_E=1.0, w_I=0.5)
    L_syn = lfp_proxy(trains_E, trains_I, synapses_E, synapses_I, J=0.1,
                      g=5.0, delay=2e-3, dt=1e-4, t_end=2.0, w_E=1,
                      w_I=-1, n_sample=1000, seed=0)

Notes
    trains_E and trains_I are lists of spike-time arrays, one per E and per
    I neuron; in the synaptic-current proxy the network's neurons are the E
    cells 0 .. N_E-1 followed by the I cells. synapses_E and synapses_I are
    pairs of index arrays (pre, post), one entry per synapse: pre indexes
    trains_E (or trains_I), post the network's neurons. Times in seconds,
    J in mV. All proxies are sampled every dt from t = 0, the format used
    by PLV.plv_population. tau_X, w_X (and N_s) must be reported. Weights
    for the current proxy: w_E = w_I = 1 gives the net input E - |I|,
    w_I = -1 gives |E| + |I|. External input is not included in the
    currents. An LFP proxy built from the population rate is coherent with
    that rate by construction.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter


def filtered_population_activity(trains, tau, dt, t_end):
    """S_X(t) = 1/N_X sum_j sum_k k_X(t - t_j^k), with the unit-area kernel
    k_X(t) = exp(-t/tau) / tau for t >= 0, sampled at t = 0, dt, 2 dt, ...
    up to t_end (seconds). N_X = len(trains); tau in seconds; S_X in Hz.

    Exact at the sample times: a spike at t_s contributes
    exp(-(t - t_s)/tau) / tau to every sample t >= t_s.
    """
    n_neurons = len(trains)
    n_steps = int(round(t_end / dt))
    t = np.concatenate([np.asarray(ts, dtype=float) for ts in trains]
                       + [np.zeros(0)])
    # first sample at or after each spike (rounding guards spikes on the grid)
    k = np.ceil(np.round(t / dt, 6)).astype(int)
    keep = k < n_steps
    weight = np.exp(-(k[keep] * dt - t[keep]) / tau)
    jumps = np.bincount(k[keep], weights=weight, minlength=n_steps)
    # S[k] = exp(-dt/tau) S[k-1] + jumps[k] / (N tau)
    return lfilter([1], [1, -np.exp(-dt / tau)], jumps / (n_neurons * tau))


def phenomenological_lfp(trains_E, trains_I, dt, t_end, tau_E=5e-3,
                         tau_I=10e-3, w_E=1.0, w_I=0.5):
    """L(t) = w_E S_E(t) + w_I S_I(t), with S_E and S_I the E and I
    population spike trains filtered by exponential kernels with time
    constants tau_E and tau_I (seconds). Returns (L, S_E, S_I), sampled
    every dt seconds from t = 0 up to t_end, in Hz.
    """
    S_E = filtered_population_activity(trains_E, tau_E, dt, t_end)
    S_I = filtered_population_activity(trains_I, tau_I, dt, t_end)
    return w_E * S_E + w_I * S_I, S_E, S_I


def arriving_input(trains, synapses, targets, delay, dt, n_steps):
    """Number of input spikes arriving in each time step at the neurons in
    targets, through synapses = (pre, post) from the neurons of trains
    (spike times shifted by delay, seconds).
    """
    pre, post = (np.asarray(x) for x in synapses)
    # synapses from each presynaptic neuron onto the sample
    out_degree = np.bincount(pre[np.isin(post, targets)],
                             minlength=len(trains))

    idx = np.concatenate([np.full(len(ts), k) for k, ts in enumerate(trains)]
                         + [np.zeros(0, dtype=int)]).astype(int)
    t = np.concatenate([np.asarray(ts, dtype=float) for ts in trains]
                       + [np.zeros(0)])
    k = np.round((t + delay) / dt)
    k = k.astype(int)
    keep = k < n_steps
    return np.bincount(k[keep], weights=out_degree[idx[keep]],
                       minlength=n_steps)


def synaptic_currents(trains_E, trains_I, synapses_E, synapses_I, J, g, delay,
                      dt, t_end, n_sample=1000, seed=None):
    """Average E and I synaptic currents (mV/ms) into a random sample of
    n_sample neurons of the network (None = all), with delta synapses:
    each spike makes the potential of its targets jump by J (E) or -g J
    (I), in mV, delay seconds later.

        I_E(t) = 1/N_s sum_i I_{E,i}(t),   I_I(t) = 1/N_s sum_i I_{I,i}(t)

    I_I is negative (hyperpolarizing). Returns (I_E, I_I), sampled every
    dt seconds from t = 0 up to t_end.
    """
    N = len(trains_E) + len(trains_I)
    if n_sample is None:
        targets = np.arange(N)
    else:
        rng = np.random.default_rng(seed)
        targets = rng.choice(N, size=n_sample, replace=False)

    n_steps = int(round(t_end / dt))
    n_E = arriving_input(trains_E, synapses_E, targets, delay, dt, n_steps)
    n_I = arriving_input(trains_I, synapses_I, targets, delay, dt, n_steps)
    # pulse of J (mV) per arriving spike, spread over one step (ms)
    dt_ms = dt * 1e3
    I_E = J * n_E / dt_ms
    I_I = -g * J * n_I / dt_ms
    return I_E / len(targets), I_I / len(targets)


def lfp_proxy(trains_E, trains_I, synapses_E, synapses_I, J, g, delay, dt,
              t_end, w_E=1.0, w_I=1.0, n_sample=1000, seed=None):
    """L(t) = 1/N_s sum_i [w_E I_{E,i}(t) + w_I I_{I,i}(t)] over a random
    sample of n_sample neurons (None = all); see synaptic_currents.
    Returns L in mV/ms, sampled every dt seconds from t = 0 up to t_end.
    """
    I_E, I_I = synaptic_currents(trains_E, trains_I, synapses_E, synapses_I,
                                 J, g, delay, dt, t_end, n_sample, seed)
    return w_E * I_E + w_I * I_I


def lfp_rate_proxy(rate, dt, sigma):
    """A population rate (Hz, sampled every dt seconds) convolved with a
    Gaussian kernel of standard deviation sigma (seconds).
    """
    return gaussian_filter1d(np.asarray(rate, dtype=float), sigma / dt)
