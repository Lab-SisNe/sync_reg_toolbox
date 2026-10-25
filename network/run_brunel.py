from brian2 import *
import numpy as np


# (g, eta) of the four regimes of Brunel (2000), Fig. 8:
# synchronous regular, synchronous irregular (fast and slow oscillations),
# and asynchronous irregular
REGIMES = {'SR': dict(g=3.0, eta=2.0),
           'SI_fast': dict(g=6.0, eta=4.0),
           'AI': dict(g=5.0, eta=2.0),
           'SI_slow': dict(g=4.5, eta=0.9)}


def run_brunel(g=4.0,
               N=12500, eta=2.0, simtime=2*second,
               epsilon=0.1,
               J=0.1*mV, D=1.5*ms, n_seed = 12345,
               synapse='delta', tau_syn_E=2*ms, tau_syn_I=2*ms,
               record_v=False, v_fraction=0.02):
    """Brunel (2000) network of LIF neurons.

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
    goes through the same kind of synapse (tau_syn_E).

    record_v : if True, the membrane potential v of the first v_fraction
               of the E and of the I neurons (at least one of each) is
               recorded at every time step, and the result has two more
               entries, vE and vI (StateMonitor, .t and .v of shape
               (n_recorded, n_steps)), e.g. for
               measures.synchrony_index.synchrony_index_voltage. The cells
               are wired at random, so the first ones are a random sample.

    The regimes of Brunel (2000) are obtained with run_brunel(**REGIMES[name]).
    """
    if synapse not in ('delta', 'exponential'):
        raise ValueError("synapse must be 'delta' or 'exponential'")

    seed(n_seed)

    # Reset session
    start_scope()

    NE = int(0.8*N)
    NI = N - NE
    CE = int(epsilon*NE)
    CI = int(epsilon*NI)
    tau_m = 20*ms
    tau_ref = 2*ms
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
        # I_E and I_I are the recurrent currents, I_ext the external one,
        # all in units of voltage (current times membrane resistance)
        eqs = '''
        dv/dt = (-(v - V_L) + I_E + I_I + I_ext)/tau_m : volt (unless refractory)
        dI_E/dt = -I_E/tau_syn_E : volt
        dI_I/dt = -I_I/tau_syn_I : volt
        dI_ext/dt = -I_ext/tau_syn_E : volt
        '''
        on_pre_E = 'I_E_post += J*tau_m/tau_syn_E'
        on_pre_I = 'I_I_post -= g*J*tau_m/tau_syn_I'
        ext_target, ext_weight = 'I_ext', J*tau_m/tau_syn_E

    G = NeuronGroup(N,
                    eqs,
                    threshold='v >= V_th',
                    reset='v = V_r',
                    refractory=tau_ref,
                    method='exact')
    G.v = 'V_r + rand()*(V_th - V_r)'
    E = G[:NE]
    I = G[NE:]

    S_E = Synapses(E, G,
                   on_pre=on_pre_E,
                   delay=D)
    S_E.connect(p=epsilon)
    S_I = Synapses(I, G,
                   on_pre=on_pre_I,
                   delay=D)
    S_I.connect(p=epsilon)

    # Threshold external rate for delta-like voltage jumps.
    # For the canonical Brunel parameterization, each neuron
    # receives CE external excitatory afferents of weight J.
    # (Also valid for exponential synapses: same total input per spike.)
    nu_thr = (V_th - V_L)/(J*CE*tau_m)
    nu_ext = eta*nu_thr

    P = PoissonInput(G,
                     ext_target, N=CE,
                     rate=nu_ext,
                     weight=ext_weight)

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
                  NE=NE, NI=NI, g=g, eta=eta, nu_ext=nu_ext,
                  S_E=S_E, S_I=S_I, J=J, D=D,
                  synapse=synapse, tau_syn_E=tau_syn_E, tau_syn_I=tau_syn_I,
                  tau_m=tau_m)
    if record_v:
        result.update(vE=vE, vI=vI)
    return result
