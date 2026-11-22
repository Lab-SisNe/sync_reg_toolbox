from brian2 import *
import numpy as np


# (g, eta, D) of the four anchor regimes of the manuscript, all with
# D = 2 ms: synchronous regular, asynchronous regular, asynchronous
# irregular and synchronous irregular. Each is the run of a (g, eta) grid
# of D = 2 ms farthest from every border of its region on the maps of
# figures/grid_gradient.py (the lines where CV2 and L_V, or PLV and
# spectral entropy, change fastest), which prints this selection, on the
# grid of this network (network/grid.py --delay 2, data/grid_D2). SI: g =
# 6.4, 6.8 and 7.2 at eta = 3.6 tie, the middle one is taken.
REGIMES = {'SR': dict(g=3.1, eta=0.8, D=2.0*ms),
           'AR': dict(g=2.9, eta=2.5, D=2.0*ms),
           'AI': dict(g=6.0, eta=1.8, D=2.0*ms),
           'SI': dict(g=6.8, eta=3.6, D=2.0*ms)}


def run_brunel(g=5.0, eta=2.0, simtime=2*second, N=12500, epsilon=0.1,
               J=0.1*mV, D=1.5*ms, *, n_seed=12345, record_v=False,
               v_fraction=0.02):
    """Brunel (2000) network of LIF neurons with delta synapses.

    Each input spike makes v jump by J (excitatory) or -g*J (inhibitory)
    after the delay D. Each pair is connected with probability epsilon.

    Refractory period: v is clamped at V_r and every input arriving during
    it, recurrent or external, is lost (on_pre multiplies the jump by
    not_refractory_post). The threshold is not tested while refractory.
    Brian keeps a neuron refractory while timestep(t - lastspike, dt) <
    timestep(tau_ref, dt), the half-open interval [0, tau_ref) after the
    spike. tau_ref = 2.1 ms (= 2 ms + dt) makes it the closed interval
    [0, 2 ms] of Brunel (2000) and NEST: an input arriving exactly 2 ms
    after the spike, as with D = 2 ms, is lost. With 2 ms it would be
    kept, and the SR regime would lock into one volley every D + dt. The
    shortest ISI is tau_ref/dt = 21 steps.

    External input: one Poisson source per neuron, at rate C_E*nu_ext (the
    superposition of C_E external afferents at nu_ext), connected one-to-one
    with weight J. A PoissonGroup emits at most one spike per time step
    (probability rate*dt), and here rate*dt = eta for the defaults
    (C_E*nu_thr = 10 kHz, dt = 0.1 ms), so it would fire at every step for
    eta >= 1: a regular drive of 10 kHz instead of Poisson at C_E*nu_ext.
    Each source therefore draws a Poisson number n of spikes per step and
    its target jumps by n*J, as with NEST's poisson_generator.

    record_v : if True, the membrane potential v of the first v_fraction
               of the E and of the I neurons (at least one of each) is
               recorded at every time step, and the result has two more
               entries, vE and vI (StateMonitor, .t and .v of shape
               (n_recorded, n_steps)), e.g. for
               measures.synchrony_index.synchrony_index_voltage. The cells
               are wired at random, so the first ones are a random sample.

    The four anchor regimes are obtained with run_brunel(**REGIMES[name]).
    """
    seed(n_seed)

    # Reset session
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

    S_E = Synapses(E, G, delay=D,
                   on_pre='v_post += J*int(not_refractory_post)')
    S_E.connect(p=epsilon)
    S_I = Synapses(I, G, delay=D,
                   on_pre='v_post -= g*J*int(not_refractory_post)')
    S_I.connect(p=epsilon)

    # Threshold external rate for delta-like voltage jumps.
    # For the canonical Brunel parameterization, each neuron
    # receives CE external excitatory afferents of weight J.
    nu_thr = (V_th - V_L)/(J*CE*tau_m)
    nu_ext = eta*nu_thr

    # n spikes of source k in this time step, drawn before the threshold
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
    if record_v:
        nE_v = max(1, int(round(v_fraction*NE)))
        nI_v = max(1, int(round(v_fraction*NI)))
        vE = StateMonitor(E, 'v', record=np.arange(nE_v))
        vI = StateMonitor(I, 'v', record=np.arange(nI_v))

    run(simtime)

    result = dict(spE=spE, spI=spI, rateE=rateE, rateI=rateI,
                  NE=NE, NI=NI, CE=CE, CI=CI, g=g, eta=eta, nu_ext=nu_ext,
                  S_E=S_E, S_I=S_I, J=J, D=D, synapse='delta',
                  tau_m=tau_m, tau_ref=tau_ref)
    if record_v:
        result.update(vE=vE, vI=vI)
    return result
