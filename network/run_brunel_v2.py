from brian2 import *
import numpy as np


# Second version of run_brunel.py, closer to Brunel (2000):
#  - every neuron receives exactly C_E = epsilon*N_E excitatory and
#    C_I = epsilon*N_I inhibitory inputs (fixed in-degree), as in the paper;
#    run_brunel.py connects each pair with probability epsilon, so the
#    in-degrees vary (1000 +- 30, 250 +- 15) and so do the firing rates
#    (37.9 +- 24.5 Hz across neurons in the AI regime, against
#    37.2 +- 2.8 Hz with fixed in-degree). connectivity='bernoulli' keeps
#    the per-pair draws.
#  - no neuron connects to itself (no autapses), with either connectivity
#  - default g = 5 (the AI regime); g = 4 is the balance point, on the
#    SR/AI border of the phase diagram
#  - arguments in the order of the manuscript listing (g, eta, simtime, N,
#    epsilon, J, D); the others are keyword-only
#  - the time step dt is set explicitly


# (g, eta, D) of the four anchor regimes of the manuscript, all with
# D = 2 ms: synchronous regular, asynchronous regular, asynchronous
# irregular and synchronous irregular. Each is the run of the NEST grid of
# D = 2 ms (data/grid_nest_D2) farthest from every border of its region on
# the maps of figures/grid_gradient.py (the lines where CV2 and L_V, or PLV
# and spectral entropy, change fastest), which prints this selection.
REGIMES = {'SR': dict(g=1.6, eta=1.8, D=2.0*ms),
           'AR': dict(g=4.0, eta=3.4, D=2.0*ms),
           'AI': dict(g=6.4, eta=2.0, D=2.0*ms),
           'SI': dict(g=6.8, eta=3.4, D=2.0*ms)}


def fixed_indegree(n_pre, n_post, C, offset, rng, chunk=500):
    """Source (i) and target (j) indices of a fixed in-degree connection:
    every target receives exactly C inputs, drawn without replacement from
    the n_pre sources, never from itself.

    Source k is network neuron offset + k; targets are network neurons
    0 .. n_post-1. Each target ranks the sources by a uniform random key and
    takes the C smallest; its own key is set above all others. The pairs
    are returned sorted by source, so that the synapses of each source are
    contiguous in memory (spike propagation is several times faster).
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


def run_brunel(g=5.0, eta=2.0, simtime=2*second, N=12500, epsilon=0.1,
               J=0.1*mV, D=1.5*ms, *, n_seed=12345,
               connectivity='fixed_indegree', synapse='delta',
               tau_syn_E=2*ms, tau_syn_I=2*ms, dt=0.1*ms, record_v=False,
               v_fraction=0.02):
    """Brunel (2000) network of LIF neurons.

    connectivity : 'fixed_indegree' every neuron receives exactly
                                    C_E = epsilon*N_E excitatory and
                                    C_I = epsilon*N_I inhibitory inputs
                                    (original model)
                   'bernoulli'      each pair is connected with probability
                                    epsilon (in-degrees vary around C_E
                                    and C_I)
    In both cases no neuron connects to itself.

    synapse : 'delta'       each input spike makes v jump by J (or -g*J)
                            after the delay D (original model)
              'exponential' each input spike starts a postsynaptic current
                            that decays with time constant tau_syn_E
                            (excitatory) or tau_syn_I (inhibitory)
                            (current-based synapses)

    The exponential currents are normalized so that one input spike moves
    v by the same total amount as the delta jump (J, or -g*J): the jump of
    the current is J*tau_m/tau_syn_E (or g*J*tau_m/tau_syn_I), so the mean
    input, and nu_thr, are the same for both synapses, and tau_syn -> 0
    recovers the delta model. The external Poisson input is excitatory and
    goes through the same kind of synapse (tau_syn_E). During the
    refractory period v is clamped at V_r and delta inputs are lost, while
    exponential currents keep decaying and act once it ends.

    dt is the simulation time step (D should be a multiple of it).

    record_v : if True, the membrane potential v of the first v_fraction
               of the E and of the I neurons (at least one of each) is
               recorded at every time step, and the result has two more
               entries, vE and vI (StateMonitor, .t and .v of shape
               (n_recorded, n_steps)), e.g. for
               measures.synchrony_index.synchrony_index_voltage. The cells
               are wired at random, so the first ones are a random sample.

    The four anchor regimes are obtained with run_brunel(**REGIMES[name]).
    """
    if synapse not in ('delta', 'exponential'):
        raise ValueError("synapse must be 'delta' or 'exponential'")
    if connectivity not in ('fixed_indegree', 'bernoulli'):
        raise ValueError("connectivity must be 'fixed_indegree' or "
                         "'bernoulli'")

    seed(n_seed)
    rng = np.random.default_rng(n_seed)

    # Reset session
    start_scope()
    defaultclock.dt = dt

    NE = int(round(0.8*N))
    NI = N - NE
    CE = int(round(epsilon*NE))
    CI = int(round(epsilon*NI))
    tau_m = 20*ms
    # 2.1 ms rather than Brunel's 2 ms: with D = 2 ms, Brian2 counts an
    # input arriving exactly tau_ref after a spike as outside the refractory
    # period (NEST discards it), which locks the SR regime into one volley
    # every D + dt; 2.1 ms reproduces the NEST dynamics
    tau_ref = 2.1*ms
    V_L = 0*mV
    V_r = 10*mV
    V_th = 20*mV

    if synapse == 'delta':
        eqs = '''
        dv/dt = -(v - V_L)/tau_m : volt (unless refractory)
        '''
        on_pre_E = 'v_post += J'
        on_pre_I = 'v_post -= g*J'
        ext_target, ext_weight = 'v', J
    else:
        eqs = '''
        dv/dt = (-(v - V_L) + I_E + I_I + I_ext)/tau_m : volt (unless refractory)
        dI_E/dt = -I_E/tau_syn_E : volt
        dI_I/dt = -I_I/tau_syn_I : volt
        dI_ext/dt = -I_ext/tau_syn_E : volt
        '''
        on_pre_E = 'I_E_post += J*tau_m/tau_syn_E'
        on_pre_I = 'I_I_post -= g*J*tau_m/tau_syn_I'
        ext_target, ext_weight = 'I_ext', J*tau_m/tau_syn_E

    G = NeuronGroup(N, eqs, threshold='v >= V_th', reset='v = V_r',
                    refractory=tau_ref, method='exact')
    G.v = 'V_r + rand()*(V_th - V_r)'
    E = G[:NE]
    I = G[NE:]

    # E cell k is network neuron k, I cell k is network neuron NE + k
    S_E = Synapses(E, G, on_pre=on_pre_E, delay=D)
    S_I = Synapses(I, G, on_pre=on_pre_I, delay=D)
    if connectivity == 'fixed_indegree':
        pre, post = fixed_indegree(NE, N, CE, 0, rng)
        S_E.connect(i=pre, j=post)
        pre, post = fixed_indegree(NI, N, CI, NE, rng)
        S_I.connect(i=pre, j=post)
    else:
        S_E.connect(condition='j != i', p=epsilon)
        S_I.connect(condition='j != i + NE', p=epsilon)

    nu_thr = (V_th - V_L)/(J*CE*tau_m)
    nu_ext = eta*nu_thr
    P = PoissonInput(G, ext_target, N=CE, rate=nu_ext, weight=ext_weight)

    spE = SpikeMonitor(E); spI = SpikeMonitor(I)
    rateE = PopulationRateMonitor(E); rateI = PopulationRateMonitor(I)
    if record_v:
        nE_v = max(1, int(round(v_fraction*NE)))
        nI_v = max(1, int(round(v_fraction*NI)))
        vE = StateMonitor(E, 'v', record=np.arange(nE_v))
        vI = StateMonitor(I, 'v', record=np.arange(nI_v))

    run(simtime)

    result = dict(spE=spE, spI=spI, rateE=rateE, rateI=rateI,
                  NE=NE, NI=NI, CE=CE, CI=CI, g=g, eta=eta, nu_ext=nu_ext,
                  S_E=S_E, S_I=S_I, J=J, D=D, connectivity=connectivity,
                  synapse=synapse, tau_syn_E=tau_syn_E, tau_syn_I=tau_syn_I,
                  tau_m=tau_m)
    if record_v:
        result.update(vE=vE, vI=vI)
    return result
