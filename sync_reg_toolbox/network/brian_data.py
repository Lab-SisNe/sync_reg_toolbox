"""
Brian 2 output as plain NumPy data for measures/
================================================

The functions in measures/ take plain arrays: spike trains as a list of
spike-time arrays, one per neuron (seconds), and signals as arrays sampled
every dt. This module turns the Brian 2 monitors of a simulation, and the
dict returned by network.run_brunel.run_brunel, into that form; it is the
only place where Brian's objects and units are read.

Functions
    spike_trains(spike_monitor, n_neurons)
        list of n_neurons spike-time arrays (s), sorted; silent neurons get
        empty arrays
    brunel_data(result)
        dict of plain data from the dict returned by run_brunel

Example
    from sync_reg_toolbox.network.run_brunel import run_brunel, REGIMES
    from sync_reg_toolbox.network.brian_data import brunel_data
    from sync_reg_toolbox.measures.CV2 import cv2_population
    data = brunel_data(run_brunel(**REGIMES['AI']))
    cv2_E = cv2_population(data['trains_E'], t_start=0.2)

The dict of brunel_data (and of network.grid.load_run) holds
    trains_E, trains_I   spike trains of the E and I neurons (s); network
                         neuron k is trains_E[k] for k < N_E, then
                         trains_I[k - N_E]
    dt, t_end            simulation step and duration (s)
    rate                 firing rate of the whole network (Hz), sampled
                         every dt from t = 0
    g, eta, J, D, CE, CI parameters (J in mV, D in s)
    synapses_E,          synapses as (pre, post) index arrays: pre indexes
    synapses_I           trains_E (trains_I), post the network neurons
                         (simulated runs only)
    t_v, v_E, v_I        sample times (s) and membrane potentials (mV,
                         float32) of the recorded cells, shape (n_cells,
                         n_samples) (only with run_brunel(...,
                         record_v=True); v_E or v_I only for the
                         populations in v_populations)
"""

import numpy as np
from brian2 import Hz, mV, second


def spike_trains(spike_monitor, n_neurons):
    """Spike times (s) of every neuron 0 .. n_neurons-1 of a Brian
    SpikeMonitor, as a list of sorted arrays (empty for silent neurons)."""
    i = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    order = np.lexsort((t, i))            # by neuron, then time
    i, t = i[order], t[order]
    return np.split(t, np.searchsorted(i, np.arange(1, n_neurons)))


def network_rate(rate_E, rate_I, N_E, N_I):
    """Firing rate of the whole network, (N_E r_E + N_I r_I) / N, from the
    rates of its E and I populations (Hz)."""
    return (N_E * rate_E + N_I * rate_I) / (N_E + N_I)


def brunel_data(result):
    """Plain data (see the module docstring) from the dict returned by
    run_brunel."""
    NE, NI = result['NE'], result['NI']
    rm = result['rateE']
    dt = float(rm.clock.dt / second)
    data = dict(
        trains_E=spike_trains(result['spE'], NE),
        trains_I=spike_trains(result['spI'], NI),
        dt=dt,
        t_end=float(rm.t[-1] / second) + dt,
        rate=network_rate(np.asarray(result['rateE'].rate / Hz),
                          np.asarray(result['rateI'].rate / Hz), NE, NI),
        g=result['g'], eta=result['eta'], J=float(result['J'] / mV),
        D=float(result['D'] / second), CE=result['CE'], CI=result['CI'])
    if 'S_E' in result:
        for name in ('E', 'I'):
            S = result['S_' + name]
            data['synapses_' + name] = (np.asarray(S.i), np.asarray(S.j))
    for key in ('t_v', 'v_E', 'v_I'):      # plain arrays already (no copy)
        if key in result:
            data[key] = result[key]
    return data
