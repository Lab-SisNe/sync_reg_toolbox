from brian2 import *
import numpy as np


def run_brunel(g=5.0,
               N=12500, eta=2.0, simtime=2*second,
               epsilon=0.1,
               J=0.1*mV, D=1.5*ms, n_seed = 12345):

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

    eqs = '''
    dv/dt = -(v - V_L)/tau_m : volt (unless refractory)
    '''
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
                   on_pre='v_post += J',
                   delay=D)
    S_E.connect(p=epsilon)
    S_I = Synapses(I, G,
                   on_pre='v_post -= g*J',
                   delay=D)
    S_I.connect(p=epsilon)

    # Threshold external rate for delta-like voltage jumps.
    # For the canonical Brunel parameterization, each neuron
    # receives CE external excitatory afferents of weight J.
    nu_thr = (V_th - V_L)/(J*CE*tau_m)
    nu_ext = eta*nu_thr

    P = PoissonInput(G,
                     'v', N=CE,
                     rate=nu_ext,
                     weight=J)

    spE = SpikeMonitor(E)
    spI = SpikeMonitor(I)
    rateE = PopulationRateMonitor(E)
    rateI = PopulationRateMonitor(I)

    run(simtime)

    return dict(spE=spE, spI=spI, rateE=rateE, rateI=rateI,
                NE=NE, NI=NI, g=g, eta=eta, nu_ext=nu_ext,
                S_E=S_E, S_I=S_I, J=J, D=D)
