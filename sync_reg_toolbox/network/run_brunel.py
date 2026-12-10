"""
The Brunel (2000) network in Brian 2
====================================

N leaky integrate-and-fire neurons (80% excitatory) with random
connectivity (probability epsilon), delta synapses with delay D, relative
inhibition g and external Poisson drive eta = nu_ext/nu_thr. REGIMES holds
the four reference points (SR, AR, AI, SI).

Functions
    run_brunel(g, eta, simtime, N, epsilon, J, D, *, n_seed, ...)
        one simulation; returns a dict of Brian monitors, synapses and
        parameters, which network.brian_data.brunel_data turns into the
        plain arrays the measures take
    fixed_indegree(n_pre, n_post, C, offset, rng)
        connections with a fixed in-degree (connectivity='fixed_indegree')

Example
    from sync_reg_toolbox.network.run_brunel import run_brunel, REGIMES
    result = run_brunel(**REGIMES['AI'])
"""

import numpy as np
from brian2 import (NeuronGroup, PopulationRateMonitor, SpikeMonitor,
                    Synapses, defaultclock, mV, ms, network_operation, run,
                    second, seed, start_scope)

# (g, eta, D) of the four reference points, all with D = 2 ms: synchronous
# regular, asynchronous regular, asynchronous irregular and synchronous
# irregular, all four runs of the D = 2 ms grid and placed on its regime
# map (figures/fig_grid_regimes.py). AI and AR are the runs farthest from
# the borders of their regions, and SI one of the three farthest (g = 6.4,
# 6.8 and 7.2 at eta = 3.6; 6.8 is kept). SR lies close to the AR border
# by choice: the cluster states deeper in the SR region (g <= 2.4), with
# their strongly harmonic spectra, are less representative of the regime.
# At the SR point each neuron fires in about every second volley of the
# ~476 Hz rhythm.
REGIMES = {'SR': dict(g=3.2, eta=1.0, D=2.0*ms),
           'AR': dict(g=4.0, eta=3.4, D=2.0*ms),
           'AI': dict(g=6.0, eta=1.8, D=2.0*ms),
           'SI': dict(g=6.8, eta=3.6, D=2.0*ms)}


def fixed_indegree(n_pre, n_post, C, offset, rng, chunk=500):
    """Source (i) and target (j) indices of a fixed in-degree connection:
    every target receives exactly C inputs, drawn without replacement from
    the n_pre sources, never from itself.

    Source k is network neuron offset + k; targets are network neurons
    0 .. n_post-1. Each target ranks the sources by a uniform random key and
    takes the C smallest; its own key is set above all others. The pairs
    are returned sorted by source.
    """
    if C > n_pre - 1:
        raise ValueError("the in-degree C must be smaller than the source "
                         "population")
    i, j = [], []
    for start in range(0, n_post, chunk):
        post = np.arange(start, min(start + chunk, n_post))
        keys = rng.random((len(post), n_pre))
        own = post - offset                  # target's index among the sources
        inside = (own >= 0) & (own < n_pre)
        keys[inside, own[inside]] = 2.0      # the other keys are < 1
        i.append(np.argpartition(keys, C, axis=1)[:, :C].ravel())
        j.append(np.repeat(post, C))
    i, j = np.concatenate(i), np.concatenate(j)
    order = np.argsort(i, kind='stable')     # by source, then target
    return i[order], j[order]


def run_brunel(g=5.0, eta=2.0, simtime=5.5*second, N=12500, epsilon=0.1,
               J=0.1*mV, D=1.5*ms, *, n_seed=12345, record_v=False,
               v_fraction=0.02, v_populations=('E', 'I'),
               connectivity='bernoulli'):
    """Brunel (2000) network of LIF neurons with delta synapses. The
    construction follows the example Brunel_2000.py of Brian 2
    (examples/frompapers) and neurodynex3.brunel_model of the Neuronal
    Dynamics exercises.

    Each input spike makes v jump by J (excitatory) or -g*J (inhibitory)
    after the delay D.

    connectivity : 'bernoulli'      (default) each pair is connected with
                                    probability epsilon, so the in-degrees
                                    vary around C_E and C_I (autapses are
                                    possible)
                   'fixed_indegree' every neuron receives exactly
                                    C_E = epsilon*N_E excitatory and
                                    C_I = epsilon*N_I inhibitory inputs, as
                                    in Brunel (2000), and no neuron connects
                                    to itself. The sources are drawn with a
                                    numpy generator seeded with n_seed.

    Refractory period: v is clamped at V_r and every input arriving during
    it, recurrent or external, is lost (on_pre multiplies the jump by
    not_refractory_post). Brian keeps a neuron refractory over the
    half-open interval [0, tau_ref) after a spike, so tau_ref = 2.1 ms
    (2 ms + dt) gives the closed interval [0, 2 ms] of NEST: an input
    arriving exactly 2 ms after a spike, as with D = 2 ms, is lost.
    Brunel (2000) sets tau_rp = 2 ms but does not say whether that end is
    included. The shortest ISI is tau_ref/dt = 21 steps.

    External input: one Poisson source per neuron at rate C_E nu_ext (C_E
    external afferents at nu_ext), connected one-to-one with weight J. A
    PoissonGroup emits at most one spike per step, with probability
    rate dt = eta here (C_E nu_thr = 10 kHz, dt = 0.1 ms), so for eta >= 1
    it would fire at every step. Each source draws instead a Poisson number
    n of spikes per step, and its target jumps by n J, as with NEST's
    poisson_generator.

    record_v : record the membrane potential of the first v_fraction of the
               neurons of each population in v_populations ('E', 'I'; at
               least one cell each) at the start of every step, as a
               StateMonitor would, into float32 arrays in mV: v_E, v_I,
               shape (n_cells, n_steps), and their times t_v (s). The
               cells are wired at random, so the first ones are a random
               sample.

    Returns a dict of Brian monitors, synapses and parameters;
    network.brian_data.brunel_data turns it into the plain arrays the
    measures take. run_brunel(**REGIMES[name]) runs a reference simulation.
    """
    if connectivity not in ('bernoulli', 'fixed_indegree'):
        raise ValueError("connectivity must be 'bernoulli' or "
                         "'fixed_indegree'")

    seed(n_seed)
    start_scope()

    NE = int(0.8*N)
    NI = N - NE
    CE = int(epsilon*NE)
    CI = int(epsilon*NI)
    tau_m = 20*ms
    tau_ref = 2.1*ms           # 2 ms, closed interval (see above)
    V_L = 0*mV
    V_r = 10*mV
    V_th = 20*mV

    eqs = '''
    dv/dt = -(v - V_L)/tau_m : volt (unless refractory)
    '''

    G = NeuronGroup(N, eqs, threshold='v >= V_th', reset='v = V_r',
                    refractory=tau_ref, method='exact')
    G.v = 'V_r + rand()*(V_th - V_r)'
    E = G[:NE]
    I = G[NE:]

    # E cell k is network neuron k, I cell k is network neuron NE + k
    S_E = Synapses(E, G, delay=D,
                   on_pre='v_post += J*int(not_refractory_post)')
    S_I = Synapses(I, G, delay=D,
                   on_pre='v_post -= g*J*int(not_refractory_post)')
    if connectivity == 'bernoulli':
        S_E.connect(p=epsilon)
        S_I.connect(p=epsilon)
    else:
        rng = np.random.default_rng(n_seed)
        pre, post = fixed_indegree(NE, N, CE, 0, rng)
        S_E.connect(i=pre, j=post)
        pre, post = fixed_indegree(NI, N, CI, NE, rng)
        S_I.connect(i=pre, j=post)

    # external rate that brings the mean potential to threshold, with C_E
    # external afferents of weight J per neuron (Brunel 2000)
    nu_thr = (V_th - V_L)/(J*CE*tau_m)
    nu_ext = eta*nu_thr

    # n: spikes of external source k in this step, drawn before the threshold
    rate_ext = CE*nu_ext
    P = NeuronGroup(N, 'n : 1', threshold='n > 0')
    P.run_regularly('n = poisson(rate_ext*dt)', when='start')
    S_P = Synapses(P, G,
                   on_pre='v_post += n_pre*J*int(not_refractory_post)')
    S_P.connect(j='i')

    spE = SpikeMonitor(E)
    spI = SpikeMonitor(I)
    rateE = PopulationRateMonitor(E)
    rateI = PopulationRateMonitor(I)
    v_record = {}
    if record_v:
        n_steps = int(round(float(simtime/defaultclock.dt)))
        for name in v_populations:
            group, n_cells = {'E': (E, NE), 'I': (I, NI)}[name]
            n_v = max(1, int(round(v_fraction*n_cells)))
            v_record[name] = (group, n_v,
                              np.empty((n_v, n_steps), dtype=np.float32))
        step = [0]

        @network_operation(when='start')
        def record_membrane_potential():
            k = step[0]
            for group, n_v, buffer in v_record.values():
                buffer[:, k] = group.v_[:n_v]*1e3       # V -> mV
            step[0] = k + 1

    run(simtime)

    result = dict(spE=spE, spI=spI, rateE=rateE, rateI=rateI,
                  NE=NE, NI=NI, CE=CE, CI=CI, g=g, eta=eta, nu_ext=nu_ext,
                  S_E=S_E, S_I=S_I, J=J, D=D, synapse='delta',
                  connectivity=connectivity,
                  tau_m=tau_m, tau_ref=tau_ref)
    if record_v:
        result['t_v'] = np.arange(n_steps)*float(defaultclock.dt/second)
        for name, (group, n_v, buffer) in v_record.items():
            result['v_' + name] = buffer
    return result
