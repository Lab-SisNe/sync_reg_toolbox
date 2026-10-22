# Returns LFP proxies of the network: the E and I population spike trains
# filtered by exponential kernels (phenomenological proxy), the weighted
# average of the synaptic currents into a sample of neurons, or the
# population rate smoothed with a Gaussian kernel

"""
LFP proxy - user tutorial
=========================

Phenomenological proxy (filtered population spike trains)
---------------------------------------------------------
The normalized population spike train of population X in {E, I},

    s_X(t) = 1/N_X sum_{j in X} sum_k delta(t - t_j^k),

is convolved with a causal exponential kernel of unit area,

    k_X(t) = (1/tau_X) exp(-t/tau_X) Theta(t),

giving the filtered population activity (in Hz, same mean as the rate)

    S_X(t) = (s_X * k_X)(t) = 1/N_X sum_{j in X} sum_k k_X(t - t_j^k),

and the proxy is

    L(t) = w_E S_E(t) + w_I S_I(t).

tau_E, tau_I, w_E and w_I are user-defined and must be reported. Example
values (illustrative, not biophysically calibrated): tau_E = 5 ms,
tau_I = 10 ms, w_E = 1, w_I = 0.5. These are the defaults of
phenomenological_lfp. This proxy only uses the spikes, so it works for any
run of the network (delta or exponential synapses).

    from network.run_brunel import run_brunel, REGIMES
    from measures.LFP import phenomenological_lfp

    result = run_brunel(**REGIMES['SI_fast'])
    L, S_E, S_I, dt = phenomenological_lfp(result, tau_E=5e-3, tau_I=10e-3,
                                           w_E=1.0, w_I=0.5)

For any spike monitor, filtered_population_activity(spike_monitor,
n_neurons, tau, dt, t_end) returns S_X alone.


Synaptic-current proxy
----------------------

    L(t) = 1/N_s sum_{i=1}^{N_s} [ w_E I_{E,i}(t) + w_I I_{I,i}(t) ]

over a random sample of N_s neurons of the network.

Synaptic currents in the Brunel model depend on run_brunel(synapse=...).
Currents are expressed by their effect on the membrane potential, in mV/ms
(the current term of dv/dt).

- synapse='delta' (default): each presynaptic spike makes v jump by J, or
  by -g J for inhibition, after the delay D, so the current into neuron i
  is a train of pulses

      I_{E,i}(t) =  J   sum_k delta(t - t_k - D)   over its E inputs,
      I_{I,i}(t) = -g J sum_k delta(t - t_k - D)   over its I inputs.

  Binned at the simulation step dt this is J x (input spikes arriving in
  the step) / dt.

- synapse='exponential': each presynaptic spike starts a current that
  decays with time constant tau_syn_E (E inputs) or tau_syn_I (I inputs),
  normalized to the same total effect on v (J, or -g J):

      I_{E,i}(t) =  (J / tau_syn_E)   sum_k exp(-(t - t_k - D) / tau_syn_E)
      I_{I,i}(t) = -(g J / tau_syn_I) sum_k exp(-(t - t_k - D) / tau_syn_I)

  for t > t_k + D. This equals I_E / tau_m and I_I / tau_m of the network
  equations.

In both cases the currents are rebuilt exactly from the recorded spikes and
the connectivity, so the simulation itself is unchanged and no currents
need to be recorded. The external Poisson drive is not included: it is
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

    result = run_brunel()      # or run_brunel(synapse='exponential',
                               #               tau_syn_E=2*ms, tau_syn_I=5*ms)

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
