from types import SimpleNamespace

import nest
import numpy as np
from brian2 import Hz, mV, ms, second

from network.run_brunel_v2 import REGIMES, fixed_indegree


# Brunel (2000) network simulated with NEST, adapted from the NEST notebook
# of the LASCON project (brunel_model.ipynb) to this repository:
#  - same arguments, defaults and REGIMES as run_brunel_v2.py (N = 12500,
#    2 s, seed 12345, dt = 0.1 ms, J = 0.1 mV, D = 1.5 ms, ...), with Brian
#    units, so the calls are the same for both simulators
#  - same network: the connections are drawn with the functions of
#    run_brunel_v2.py and passed to NEST, so for the same n_seed the NEST
#    and Brian networks (fixed in-degree) have exactly the same synapses.
#    The notebook used NEST's fixed_indegree rule, which by default allows
#    autapses and multiple synapses between the same pair; here neither
#    occurs.
#  - initial potentials uniform in [V_r, V_th), as in Brian (the notebook
#    starts every neuron at E_L = 0)
#  - optional exponential synapses (iaf_psc_exp), normalized as in
#    run_brunel_v2.py
#  - the returned dict has objects that look like the Brian monitors and
#    synapses (spE, spI, rateE, rateI, S_E, S_I, and vE, vI with
#    record_v=True), so every function in measures/ works on it unchanged
#
# The two simulators order a time step differently: NEST adds the input
# spikes before the threshold test, Brian after it, so in Brian a spike
# takes effect one step (dt) later, as if the delay were D + dt. Rates, CV
# and synchrony agree, but the fastest rhythms are a little faster in NEST
# (SR: 333 Hz against 312.5 Hz; SI fast: period 5.5 ms against 5.8-5.9
# ms). With D + dt in NEST, SR is identical to Brian.


def bernoulli(n_pre, n_post, p, offset, rng, chunk=500):
    """Source (i) and target (j) indices of a random connection where each
    pair is connected with probability p, except a neuron with itself.

    Source k is network neuron offset + k; targets are network neurons
    0 .. n_post-1. The pairs are returned sorted by source.
    """
    i, j = [], []
    for start in range(0, n_post, chunk):
        post = np.arange(start, min(start + chunk, n_post))
        connected = rng.random((len(post), n_pre)) < p
        own = post - offset                  # target's index among the sources
        inside = (own >= 0) & (own < n_pre)
        connected[np.nonzero(inside)[0], own[inside]] = False
        rows, cols = np.nonzero(connected)
        i.append(cols)
        j.append(post[rows])
    i, j = np.concatenate(i), np.concatenate(j)
    order = np.argsort(i, kind='stable')
    return i[order], j[order]


def spikes_like_monitor(recorder, first_id, n_neurons, dt):
    """Spikes of a NEST spike_recorder as an object like a Brian
    SpikeMonitor (.i from 0, .t in seconds with units, .clock.dt).

    NEST stamps a spike at the end of the time step in which the threshold
    is crossed, Brian at its start: times are shifted by -dt to Brian's
    convention, and sorted by time as in Brian.
    """
    events = recorder.get('events')
    i = np.asarray(events['senders']) - first_id
    t = np.asarray(events['times']) * 1e-3 - dt
    order = np.lexsort((i, t))
    return SimpleNamespace(i=i[order].astype(np.int32), t=t[order]*second,
                           clock=SimpleNamespace(dt=dt*second),
                           source=SimpleNamespace(N=n_neurons))


def rate_like_monitor(spikes, n_neurons, n_steps, dt):
    """Population rate in every time step, as a Brian
    PopulationRateMonitor (.t, .rate with units, .clock.dt)."""
    k = np.round(np.asarray(spikes.t / second) / dt).astype(int)
    counts = np.bincount(k, minlength=n_steps)[:n_steps]
    return SimpleNamespace(t=np.arange(n_steps)*dt*second,
                           rate=counts/(n_neurons*dt)*Hz,
                           clock=SimpleNamespace(dt=dt*second))


def voltage_like_monitor(multimeter, first_id, n_recorded, dt):
    """Membrane potentials of a NEST multimeter as an object like a Brian
    StateMonitor (.t, .v of shape (n_recorded, n_samples), with units,
    .record, .clock.dt).

    NEST records V_m at the end of each time step (t = dt, ..., simtime),
    Brian at its start (t = 0, ..., simtime - dt); both are the potential
    at time t, after any reset, so the times are kept as they are.
    """
    events = multimeter.get('events')
    i = np.asarray(events['senders']) - first_id
    t = np.asarray(events['times']) * 1e-3
    order = np.lexsort((t, i))                   # by neuron, then time
    v = np.asarray(events['V_m'])[order].reshape(n_recorded, -1)
    t = t[order][:v.shape[1]]
    return SimpleNamespace(t=t*second, v=v*mV, record=np.arange(n_recorded),
                           clock=SimpleNamespace(dt=dt*second))


def run_brunel(g=5.0, eta=2.0, simtime=2*second, N=12500, epsilon=0.1,
               J=0.1*mV, D=1.5*ms, *, n_seed=12345,
               connectivity='fixed_indegree', synapse='delta',
               tau_syn_E=2*ms, tau_syn_I=2*ms, dt=0.1*ms, n_threads=4,
               record_v=False, v_fraction=0.02):
    """Brunel (2000) network of LIF neurons, simulated with NEST.

    The arguments are those of run_brunel_v2.run_brunel (see there), plus

    n_threads : number of NEST threads. The external Poisson input is drawn
                by NEST's random generators, one per thread, so a
                simulation is reproducible for the same n_seed and
                n_threads; the connections and initial potentials depend
                on n_seed only.

    synapse : 'delta'       iaf_psc_delta: each input spike makes v jump by
                            J (or -g*J) after the delay D; inputs that
                            arrive during the refractory period are lost
              'exponential' iaf_psc_exp: each input spike starts a current
                            that decays with tau_syn_E or tau_syn_I and
                            moves v by the same total amount (J, or -g*J);
                            currents keep decaying during the refractory
                            period and act once it ends

    record_v : as in run_brunel_v2.run_brunel; V_m is recorded by NEST
               multimeters, one sample per time step

    Returns a dict like run_brunel_v2.run_brunel, with objects that look
    like the Brian monitors (spE, spI, rateE, rateI, and vE, vI with
    record_v=True) and synapses (S_E, S_I).
    """
    if synapse not in ('delta', 'exponential'):
        raise ValueError("synapse must be 'delta' or 'exponential'")
    if connectivity not in ('fixed_indegree', 'bernoulli'):
        raise ValueError("connectivity must be 'fixed_indegree' or "
                         "'bernoulli'")

    rng = np.random.default_rng(n_seed)

    # Reset NEST
    nest.ResetKernel()
    if hasattr(nest, 'VerbosityLevel'):          # NEST >= 3.9
        nest.verbosity = nest.VerbosityLevel.WARNING
    else:
        nest.set_verbosity('M_WARNING')
    nest.resolution = float(dt/ms)
    nest.total_num_virtual_procs = n_threads
    nest.rng_seed = n_seed
    nest.print_time = False

    NE = int(round(0.8*N))
    NI = N - NE
    CE = int(round(epsilon*NE))
    CI = int(round(epsilon*NI))
    tau_m = 20*ms
    tau_ref = 2*ms
    V_L = 0*mV
    V_r = 10*mV
    V_th = 20*mV

    # NEST works in ms and mV (and pA for currents)
    neuron_params = {'tau_m': float(tau_m/ms), 't_ref': float(tau_ref/ms),
                     'E_L': float(V_L/mV), 'V_reset': float(V_r/mV),
                     'V_th': float(V_th/mV), 'C_m': 1.0}       # pF
    if synapse == 'delta':
        model = 'iaf_psc_delta'
        neuron_params['refractory_input'] = False
        w_E = float(J/mV)                                       # mV
        w_I = -g*float(J/mV)
    else:
        # the current jump w (pA) moves v by w*tau_syn/C_m in total, so
        # w = J*C_m/tau_syn
        model = 'iaf_psc_exp'
        neuron_params['tau_syn_ex'] = float(tau_syn_E/ms)
        neuron_params['tau_syn_in'] = float(tau_syn_I/ms)
        w_E = float(J/mV)*neuron_params['C_m']/float(tau_syn_E/ms)
        w_I = -g*float(J/mV)*neuron_params['C_m']/float(tau_syn_I/ms)

    nodes = nest.Create(model, N, params=neuron_params)
    first = nodes[0].global_id        # E cell k is node first + k,
    E = nodes[:NE]                    # I cell k is node first + NE + k
    I = nodes[NE:]

    # connections, drawn as in run_brunel_v2 (same rng, same order)
    if connectivity == 'fixed_indegree':
        pre_E, post_E = fixed_indegree(NE, N, CE, 0, rng)
        pre_I, post_I = fixed_indegree(NI, N, CI, NE, rng)
    else:
        pre_E, post_E = bernoulli(NE, N, epsilon, 0, rng)
        pre_I, post_I = bernoulli(NI, N, epsilon, NE, rng)
    for pre, post, offset, w in ((pre_E, post_E, 0, w_E),
                                 (pre_I, post_I, NE, w_I)):
        nest.Connect(first + offset + pre, first + post, 'one_to_one',
                     {'weight': np.full(len(pre), w),
                      'delay': np.full(len(pre), float(D/ms))})

    nodes.V_m = rng.uniform(float(V_r/mV), float(V_th/mV), N)

    # external drive: one Poisson train of rate C_E*nu_ext to every neuron
    # (NEST draws an independent train for each target)
    nu_thr = (V_th - V_L)/(J*CE*tau_m)
    nu_ext = eta*nu_thr
    noise = nest.Create('poisson_generator',
                        params={'rate': float(CE*nu_ext/Hz)})
    nest.Connect(noise, nodes, syn_spec={'weight': w_E,
                                         'delay': float(D/ms)})

    rec_E = nest.Create('spike_recorder')
    rec_I = nest.Create('spike_recorder')
    nest.Connect(E, rec_E)
    nest.Connect(I, rec_I)
    if record_v:
        nE_v = max(1, int(round(v_fraction*NE)))
        nI_v = max(1, int(round(v_fraction*NI)))
        mm_E, mm_I = nest.Create('multimeter', 2,
                                 params={'record_from': ['V_m'],
                                         'interval': float(dt/ms)})
        nest.Connect(mm_E, E[:nE_v])
        nest.Connect(mm_I, I[:nI_v])

    nest.Simulate(float(simtime/ms))

    dt_s = float(dt/second)
    n_steps = int(round(float(simtime/dt)))
    spE = spikes_like_monitor(rec_E, first, NE, dt_s)
    spI = spikes_like_monitor(rec_I, first + NE, NI, dt_s)
    rateE = rate_like_monitor(spE, NE, n_steps, dt_s)
    rateI = rate_like_monitor(spI, NI, n_steps, dt_s)
    S_E = SimpleNamespace(i=pre_E.astype(np.int32), j=post_E.astype(np.int32),
                          source=SimpleNamespace(N=NE))
    S_I = SimpleNamespace(i=pre_I.astype(np.int32), j=post_I.astype(np.int32),
                          source=SimpleNamespace(N=NI))

    result = dict(spE=spE, spI=spI, rateE=rateE, rateI=rateI,
                  NE=NE, NI=NI, CE=CE, CI=CI, g=g, eta=eta, nu_ext=nu_ext,
                  S_E=S_E, S_I=S_I, J=J, D=D, connectivity=connectivity,
                  synapse=synapse, tau_syn_E=tau_syn_E, tau_syn_I=tau_syn_I,
                  tau_m=tau_m, simulator='nest', n_threads=n_threads)
    if record_v:
        result.update(vE=voltage_like_monitor(mm_E, first, nE_v, dt_s),
                      vI=voltage_like_monitor(mm_I, first + NE, nI_v, dt_s))
    return result
