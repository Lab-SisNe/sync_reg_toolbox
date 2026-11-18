# Grid of (g, eta) simulations of the Brunel network with NEST
# (network/run_brunel_nest.py), covering the phase diagram of Brunel (2000),
# Fig. 2: g = 0.4, 0.8, ..., 8 and eta = 0.2, 0.4, ..., 4 (20 x 20 runs).
# Every run uses the same network (same seed: same synapses and initial
# potentials); all other parameters are the defaults of run_brunel
# (N = 12500, 2 s, dt = 0.1 ms, D = 1.5 ms, J = 0.1 mV, delta synapses).
#
# The spikes of each run are stored in data/grid_nest/g<g>_eta<eta>.npz
# (np.savez_compressed):
#   i       neuron of each spike, in time order (uint16; E cells
#           0 .. NE-1, then I cells NE .. N-1)
#   counts  number of spikes in each time step (uint16): spike times are on
#           the dt grid (Brian's convention, start of the step), so the step
#           of every spike is np.repeat(np.arange(len(counts)), counts)
#   and the parameters of the run (g, eta, N, NE, dt, simtime, n_seed, ...).
# That is 2 bytes per spike before compression (16 with float times and
# int64 indices). The synapses are not stored: they depend only on the
# seed and are rebuilt by load_run(path, synapses=True).
#
# Runs already stored are skipped, so an interrupted grid is resumed by
# running the script again. At the end, data/grid_nest/summary.csv lists
# the mean E and I rates of every run.
#
# Run from the repository root:
#   python network/grid_nest.py                (full grid, D = 1.5 ms)
#   python network/grid_nest.py --delay 2      (D = 2 ms, in data/grid_nest_D2)
#   python network/grid_nest.py --help         (simulation time, threads, ...)
#
# load_run returns a dict like run_brunel's, so the functions in measures/
# work on stored runs:
#   from network.grid_nest import load_run
#   result = load_run('data/grid_nest/g5.2_eta2.0.npz')
# regime_run(name) is the run of an anchor regime (REGIMES of
# run_brunel_v2.py): the stored grid run, or the same simulation again.

import argparse
import csv
import glob
import inspect
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
from brian2 import Hz, mV, ms, second

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

G_VALUES = np.round(0.4*np.arange(1, 21), 1)        # 0.4, 0.8, ..., 8.0
ETA_VALUES = np.round(0.2*np.arange(1, 21), 1)      # 0.2, 0.4, ..., 4.0
OUT_DIR = 'data/grid_nest'  # for D = 1.5 ms; data/grid_nest_D<D> otherwise
T_START = 0.2              # s, transient left out of the rates in summary.csv


def grid_dir(D):
    """Folder of the grid with delay D (ms)."""
    return OUT_DIR if D == 1.5 else f'{OUT_DIR}_D{D:g}'


def run_path(out_dir, g, eta):
    return os.path.join(out_dir, f'g{g:.1f}_eta{eta:.1f}.npz')


def regime_run(name):
    """The NEST run of an anchor regime (network.run_brunel_v2.REGIMES): the
    stored grid run if there is one with the seed, threads and length of
    run_brunel's defaults (spike for spike the same simulation), else
    simulated again."""
    from network.run_brunel_nest import REGIMES, run_brunel
    params = REGIMES[name]
    path = os.path.join(ROOT, run_path(grid_dir(float(params['D']/ms)),
                                       params['g'], params['eta']))
    if os.path.exists(path):
        defaults = inspect.signature(run_brunel).parameters
        with np.load(path) as f:
            same = (int(f['n_seed']) == defaults['n_seed'].default
                    and int(f['n_threads']) == defaults['n_threads'].default
                    and np.isclose(float(f['simtime']),
                                   float(defaults['simtime'].default/second)))
        if same:
            return load_run(path)
    return run_brunel(**params)


def save_run(path, result, simtime, n_seed, n_threads, wall_time):
    """Store the spikes of a run_brunel_nest result (format above). The
    file is written under a temporary name and then renamed, so that an
    interrupted run leaves no partial file."""
    import nest
    NE, NI = result['NE'], result['NI']
    if NE + NI > np.iinfo(np.uint16).max:
        raise ValueError("uint16 neuron indices need N <= 65535")
    dt = float(result['rateE'].clock.dt/second)
    n_steps = len(result['rateE'].t)
    i = np.concatenate([result['spE'].i, result['spI'].i + NE])
    t = np.concatenate([np.asarray(result['spE'].t/second),
                        np.asarray(result['spI'].t/second)])
    k = np.round(t/dt).astype(np.int64)
    order = np.lexsort((i, k))                      # by time step, then neuron
    counts = np.bincount(k, minlength=n_steps)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        np.savez_compressed(
            f, i=i[order].astype(np.uint16), counts=counts.astype(np.uint16),
            g=result['g'], eta=result['eta'], N=NE + NI, NE=NE,
            CE=result['CE'], CI=result['CI'], dt=dt, simtime=simtime,
            J_mV=float(result['J']/mV), D_ms=float(result['D']/ms),
            n_seed=n_seed, n_threads=n_threads, wall_time=wall_time,
            connectivity=result['connectivity'], synapse=result['synapse'],
            nest_version=nest.__version__)
    os.replace(tmp, path)


def load_run(path, synapses=False):
    """A stored run as a dict like the one returned by run_brunel (spE,
    spI, rateE, rateI with the interface of the Brian monitors, NE, NI, g,
    eta, J, D, ...). synapses=True also rebuilds S_E and S_I (needed by
    measures.LFP.lfp_proxy), drawn again from the seed of the run."""
    with np.load(path) as f:
        data = {key: f[key] for key in f.files}
    dt = float(data['dt'])
    NE, N = int(data['NE']), int(data['N'])
    counts = data['counts'].astype(np.int64)
    n_steps = len(counts)
    k = np.repeat(np.arange(n_steps), counts)
    i = data['i'].astype(np.int32)

    def monitors(cells, offset, n):
        spikes = SimpleNamespace(i=i[cells] - offset, t=k[cells]*dt*second,
                                 clock=SimpleNamespace(dt=dt*second),
                                 source=SimpleNamespace(N=n))
        rate = SimpleNamespace(t=np.arange(n_steps)*dt*second,
                               rate=np.bincount(k[cells], minlength=n_steps)
                               / (n*dt)*Hz,
                               clock=SimpleNamespace(dt=dt*second))
        return spikes, rate

    spE, rateE = monitors(i < NE, 0, NE)
    spI, rateI = monitors(i >= NE, NE, N - NE)
    result = dict(spE=spE, spI=spI, rateE=rateE, rateI=rateI,
                  NE=NE, NI=N - NE, CE=int(data['CE']), CI=int(data['CI']),
                  g=float(data['g']), eta=float(data['eta']),
                  J=float(data['J_mV'])*mV, D=float(data['D_ms'])*ms,
                  connectivity=str(data['connectivity']),
                  synapse=str(data['synapse']), tau_m=20*ms,
                  simulator='nest', n_seed=int(data['n_seed']))
    if synapses:
        from network.run_brunel_v2 import fixed_indegree
        if result['connectivity'] != 'fixed_indegree':
            raise ValueError("only fixed_indegree synapses can be rebuilt")
        rng = np.random.default_rng(result['n_seed'])  # as in run_brunel_nest
        for name, n_pre, C, offset in (('S_E', NE, result['CE'], 0),
                                       ('S_I', N - NE, result['CI'], NE)):
            pre, post = fixed_indegree(n_pre, N, C, offset, rng)
            result[name] = SimpleNamespace(i=pre.astype(np.int32),
                                           j=post.astype(np.int32),
                                           source=SimpleNamespace(N=n_pre))
    return result


def run_grid(g_values, eta_values, simtime, out_dir, n_seed, n_threads,
             D=1.5):
    """Simulate every (g, eta) pair not yet stored in out_dir, with delay
    D (ms)."""
    from network.run_brunel_nest import run_brunel
    os.makedirs(out_dir, exist_ok=True)
    pairs = [(g, eta) for g in g_values for eta in eta_values]
    todo = [(g, eta) for g, eta in pairs
            if not os.path.exists(run_path(out_dir, g, eta))]
    print(f"{len(pairs) - len(todo)} of {len(pairs)} runs already stored, "
          f"{len(todo)} to go", flush=True)
    start = time.time()
    for n, (g, eta) in enumerate(todo, 1):
        t0 = time.time()
        try:
            result = run_brunel(g, eta, simtime*second, D=D*ms,
                                n_seed=n_seed, n_threads=n_threads)
            wall_time = time.time() - t0
            save_run(run_path(out_dir, g, eta), result, simtime, n_seed,
                     n_threads, wall_time)
            n_spikes = len(result['spE'].i) + len(result['spI'].i)
            del result
            print(f"[{n}/{len(todo)}] g = {g:.1f}, eta = {eta:.1f}: "
                  f"{n_spikes} spikes, {wall_time:.0f} s "
                  f"(total {(time.time() - start)/60:.0f} min)", flush=True)
        except Exception as error:          # log it and go on with the grid
            print(f"[{n}/{len(todo)}] g = {g:.1f}, eta = {eta:.1f}: FAILED "
                  f"({error!r})", flush=True)


def write_summary(out_dir):
    """summary.csv: g, eta, mean E and I rates after T_START, number of
    spikes and wall time of every stored run."""
    rows = []
    for path in glob.glob(os.path.join(out_dir, 'g*_eta*.npz')):
        with np.load(path) as f:
            dt, NE, N = float(f['dt']), int(f['NE']), int(f['N'])
            counts, i = f['counts'], f['i']
            first = int(counts[:int(round(T_START/dt))].sum())  # spikes before T_START
            T = len(counts)*dt - T_START
            late = i[first:]
            rows.append(dict(g=float(f['g']), eta=float(f['eta']),
                             rate_E=np.sum(late < NE)/(NE*T),
                             rate_I=np.sum(late >= NE)/((N - NE)*T),
                             n_spikes=len(i), wall_time_s=float(f['wall_time']),
                             file=os.path.basename(path)))
    rows.sort(key=lambda row: (row['g'], row['eta']))
    with open(os.path.join(out_dir, 'summary.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f'{value:.4g}' if isinstance(value, float)
                                   else value) for key, value in row.items()})
    print(f"summary of {len(rows)} runs in "
          f"{os.path.join(out_dir, 'summary.csv')}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='20 x 20 (g, eta) grid of NEST simulations of the Brunel '
                    'network')
    parser.add_argument('--simtime', type=float, default=2.0,
                        help='simulated time per run (s), default 2')
    parser.add_argument('--threads', type=int, default=4,
                        help='NEST threads, default 4')
    parser.add_argument('--seed', type=int, default=12345,
                        help='seed of every run, default 12345')
    parser.add_argument('--delay', type=float, default=1.5,
                        help='synaptic delay D (ms), default 1.5')
    parser.add_argument('--out', default=None,
                        help=f'output folder, default {OUT_DIR} for D = 1.5 '
                             f'ms and {OUT_DIR}_D<D> otherwise')
    args = parser.parse_args()
    out = args.out or grid_dir(args.delay)
    # a resumed grid must not mix delays
    stored = glob.glob(os.path.join(out, 'g*_eta*.npz'))
    if stored:
        with np.load(stored[0]) as f:
            if not np.isclose(float(f['D_ms']), args.delay):
                raise SystemExit(f"{out} holds runs with D = "
                                 f"{float(f['D_ms']):g} ms; use another --out")
    run_grid(G_VALUES, ETA_VALUES, args.simtime, out, args.seed,
             args.threads, args.delay)
    write_summary(out)
