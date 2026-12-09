"""
LFP proxies - user guide
========================

Metric
    Continuous population signals that stand in for a local field potential
    in a network of point neurons (they are not extracellular voltages):
    - filtered population spikes (phenomenological proxy): the population
      spike trains s_X(t) = 1/N_X sum_j s_j(t), X in {E, I}, convolved with
      causal exponential kernels of unit area,
          k_X(t) = exp(-t/tau_X) Theta(t) / tau_X,   S_X = s_X * k_X,
          L(t) = w_E S_E(t) + w_I S_I(t);
    - synaptic currents, after Mazzoni et al. (2008, 2015): the E and I
      synaptic currents received by a random sample of N_s E neurons (the
      pyramidal cells of those studies),
          L_syn(t) = 1/N_s sum_i [w_E I_E,i(t) + w_I I_I,i(t)],
      rebuilt exactly from the spikes and the connectivity of a network
      with delta synapses (pulses of J and -gJ after a delay), in mV/ms,
      I_I negative;
    - a Gaussian-smoothed population rate.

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
        (I_E, I_I), averages over a sample of E neurons
    lfp_proxy(trains_E, trains_I, synapses_E, synapses_I, J, g, delay, dt,
              t_end, w_E=1.0, w_I=-1.0, n_sample=1000, seed=None)
        L_syn
    lfp_rate_proxy(rate, dt, sigma)
        a rate smoothed with a Gaussian of standard deviation sigma

Example
    from sync_reg_toolbox.measures.LFP import phenomenological_lfp, lfp_proxy
    L, S_E, S_I = phenomenological_lfp(trains_E, trains_I, dt=1e-4,
                                       t_end=2.0)
    L_syn = lfp_proxy(trains_E, trains_I, synapses_E, synapses_I, J=0.1,
                      g=5.0, delay=2e-3, dt=1e-4, t_end=2.0, seed=0)

Notes
    trains_E and trains_I are lists of spike-time arrays, one per E and per
    I neuron. In the synaptic-current proxy the network's neurons are the E
    cells 0 .. N_E-1 followed by the I cells, and synapses_E (synapses_I)
    is a pair of index arrays (pre, post), one entry per synapse: pre
    indexes trains_E (trains_I), post the network's neurons. Times in
    seconds, J in mV. All proxies are sampled every dt from t = 0, as
    PLV.plv_population expects. The default tau_X and w_X are illustrative,
    not calibrated to biophysics: report the values used, and N_s. For the
    current proxy, the default w_E = 1, w_I = -1 gives |E| + |I|, the proxy
    of Mazzoni et al. (2008), and w_I = 1 the net input E - |I|; external
    input is not included. A proxy built from the
    population rate is coherent with that rate by construction.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

from sync_reg_toolbox.helpers.time_grid import EDGE_TOLERANCE
from sync_reg_toolbox.helpers.trains import flatten


def filtered_population_activity(trains, tau, dt, t_end):
    """S_X(t) = 1/N_X sum_j sum_k k_X(t - t_jk) (Hz), with the kernel
    k_X(t) = exp(-t/tau) / tau for t >= 0, at t = 0, dt, 2 dt, ... < t_end;
    N_X = len(trains). Exact at the samples: a spike at t_s adds
    exp(-(t - t_s)/tau) / tau to every sample t >= t_s."""
    n_steps = int(round(t_end / dt))
    _, t = flatten(trains)
    # first sample at or after each spike; with the margin of
    # helpers/time_grid, a spike on a sample keeps it despite float error
    k = np.ceil(t / dt - EDGE_TOLERANCE).astype(int)
    keep = k < n_steps
    weight = np.exp(-(k[keep] * dt - t[keep]) / tau)
    jumps = np.bincount(k[keep], weights=weight, minlength=n_steps)
    # S[k] = exp(-dt/tau) S[k-1] + jumps[k] / (N tau)
    return lfilter([1], [1, -np.exp(-dt / tau)], jumps / (len(trains) * tau))


def phenomenological_lfp(trains_E, trains_I, dt, t_end, tau_E=5e-3,
                         tau_I=10e-3, w_E=1.0, w_I=0.5):
    """L(t) = w_E S_E(t) + w_I S_I(t), with S_E and S_I the E and I
    population spike trains filtered with time constants tau_E and tau_I
    (s). Returns (L, S_E, S_I), in Hz, sampled every dt from t = 0."""
    S_E = filtered_population_activity(trains_E, tau_E, dt, t_end)
    S_I = filtered_population_activity(trains_I, tau_I, dt, t_end)
    return w_E * S_E + w_I * S_I, S_E, S_I


def arriving_input(trains, synapses, targets, delay, dt, n_steps):
    """Number of input spikes from the neurons of trains that arrive at the
    neurons in targets in each time step, through synapses = (pre, post),
    delay seconds after they are emitted."""
    pre, post = (np.asarray(x) for x in synapses)
    # synapses from each presynaptic neuron onto the targets
    out_degree = np.bincount(pre[np.isin(post, targets)],
                             minlength=len(trains))
    idx, t = flatten(trains)
    k = np.round((t + delay) / dt).astype(int)
    keep = k < n_steps
    return np.bincount(k[keep], weights=out_degree[idx[keep]],
                       minlength=n_steps)


def synaptic_currents(trains_E, trains_I, synapses_E, synapses_I, J, g, delay,
                      dt, t_end, n_sample=1000, seed=None):
    """Mean E and I synaptic currents (mV/ms) into a random sample of
    n_sample E neurons (None: all), with delta synapses: each spike makes
    the potential of its targets jump by J (E) or -g J (I), in mV, delay
    seconds later, spread here over one step.
        I_E(t) = 1/N_s sum_i I_E,i(t),   I_I(t) = 1/N_s sum_i I_I,i(t)
    Returns (I_E, I_I), sampled every dt from t = 0."""
    N_E = len(trains_E)          # the E cells are neurons 0 .. N_E - 1
    if n_sample is None:
        targets = np.arange(N_E)
    else:
        rng = np.random.default_rng(seed)
        targets = rng.choice(N_E, size=n_sample, replace=False)

    n_steps = int(round(t_end / dt))
    n_E = arriving_input(trains_E, synapses_E, targets, delay, dt, n_steps)
    n_I = arriving_input(trains_I, synapses_I, targets, delay, dt, n_steps)
    dt_ms = dt * 1e3
    I_E = J * n_E / dt_ms
    I_I = -g * J * n_I / dt_ms
    return I_E / len(targets), I_I / len(targets)


def lfp_proxy(trains_E, trains_I, synapses_E, synapses_I, J, g, delay, dt,
              t_end, w_E=1.0, w_I=-1.0, n_sample=1000, seed=None):
    """L_syn(t) = 1/N_s sum_i [w_E I_E,i(t) + w_I I_I,i(t)] (mV/ms) over a
    random sample of n_sample E neurons (see synaptic_currents). I_I is
    negative, so the default w_I = -1 gives |I_E| + |I_I| (Mazzoni et al.
    2008) and w_I = 1 the net input I_E - |I_I|."""
    I_E, I_I = synaptic_currents(trains_E, trains_I, synapses_E, synapses_I,
                                 J, g, delay, dt, t_end, n_sample, seed)
    return w_E * I_E + w_I * I_I


def lfp_rate_proxy(rate, dt, sigma):
    """A population rate (Hz, sampled every dt) convolved with a Gaussian
    of standard deviation sigma (s), cut at 4 sigma (scipy's
    gaussian_filter1d)."""
    return gaussian_filter1d(np.asarray(rate, dtype=float), sigma / dt)
