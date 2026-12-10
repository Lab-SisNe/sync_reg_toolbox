"""
The (g, eta) grid of the Brunel network
=======================================

Grid of (g, eta) simulations of the Brunel network (run_brunel.py),
covering the phase diagram of Brunel (2000), Fig. 2: g = 0.4, 0.8, ..., 8
and eta = 0.2, 0.4, ..., 4 (20 x 20 runs). Every run uses the same network
(same seed: same synapses and initial potentials); all other parameters
are the defaults of run_brunel (N = 12500, 5.5 s, dt = 0.1 ms, J = 0.1 mV),
with D = 2 ms, the delay of Brunel (2000), Fig. 2C, unless --delay says
otherwise.

The spikes of each run are stored in data/grid_D<D>/g<g>_eta<eta>.npz
(np.savez_compressed):
  i       neuron of each spike, in time order (uint16; E cells
          0 .. NE-1, then I cells NE .. N-1)
  counts  number of spikes in each time step (uint16): spike times are on
          the dt grid (start of the step), so the step of every spike is
          np.repeat(np.arange(len(counts)), counts)
  and the parameters of the run (g, eta, N, NE, dt, simtime, n_seed, ...),
  the in-degree of every neuron (indegree_E, indegree_I, uint16) and the
  shortest ISI of the run in time steps (min_isi_steps).

Runs already stored are skipped, so an interrupted grid is resumed by
running the script again. At the end, data/grid_D<D>/summary.csv lists the
mean E and I rates of every run.

Run from the repository root:
  python sync_reg_toolbox/network/grid.py [options]
with the options
  (none)          full grid, D = 2 ms, in data/grid_D2
  --delay 1.5     D = 1.5 ms, in data/grid_D1.5
  --jobs 4        4 runs in parallel
  --help          simulation time, seed, ...

load_run returns a stored run as the plain data of
network.brian_data.brunel_data, which the functions in measures/ take:
  from sync_reg_toolbox.network.grid import load_run
  data = load_run('data/grid_D2/g6.0_eta1.8.npz')
regime_run(name) is a reference simulation (REGIMES of run_brunel.py),
in the same form. Each is simulated once and stored in
data/reference/<name>.npz (same format); later calls load it. With the
option --reference, the script runs only the four reference simulations.
"""

import argparse
import csv
import glob
import inspect
import multiprocessing
import os
import time

import numpy as np
from brian2 import mV, ms, second

# the repository root, two folders above this file
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

G_VALUES = np.round(0.4*np.arange(1, 21), 1)        # 0.4, 0.8, ..., 8.0
ETA_VALUES = np.round(0.2*np.arange(1, 21), 1)      # 0.2, 0.4, ..., 4.0
OUT_DIR = 'data/grid'      # the grid with delay D goes to data/grid_D<D>
REFERENCE_DIR = 'data/reference'   # the reference simulations
T_START = 0.5              # s, transient left out of the rates in summary.csv
                           # (T_START of figures/settings.py)


def grid_dir(D):
    """Folder of the grid with delay D (ms)."""
    return f'{OUT_DIR}_D{D:g}'


def run_path(out_dir, g, eta):
    return os.path.join(out_dir, f'g{g:.1f}_eta{eta:.1f}.npz')


def reference_path(name):
    return os.path.join(ROOT, REFERENCE_DIR, f'{name}.npz')


def stored_matches(path, g, eta, D, simtime, n_seed):
    """Whether the run stored in path has these parameters (D in ms,
    simtime in s)."""
    if not os.path.exists(path):
        return False
    with np.load(path) as f:
        return (np.isclose(float(f['g']), g) and np.isclose(float(f['eta']), eta)
                and np.isclose(float(f['D_ms']), D)
                and np.isclose(float(f['simtime']), simtime)
                and int(f['n_seed']) == n_seed)


def regime_run(name, simtime=None, n_seed=None):
    """A reference simulation (network.run_brunel.REGIMES), simtime (s)
    long with seed n_seed (default: those of run_brunel), as the plain
    data of network.brian_data.brunel_data (without the synapses). The run
    is stored in data/reference/<name>.npz the first time and loaded from
    there afterwards; a stored run with other parameters is replaced."""
    from sync_reg_toolbox.network.run_brunel import REGIMES, run_brunel
    defaults = inspect.signature(run_brunel).parameters
    if simtime is None:
        simtime = float(defaults['simtime'].default/second)
    if n_seed is None:
        n_seed = defaults['n_seed'].default
    params = REGIMES[name]
    g, eta, D = params['g'], params['eta'], float(params['D']/ms)
    path = reference_path(name)
    if not stored_matches(path, g, eta, D, simtime, n_seed):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        line = run_one((g, eta, simtime, D, n_seed, path))
        print(f"reference simulation {name}: {line}", flush=True)
        if 'FAILED' in line:
            raise RuntimeError(f"reference simulation {name}: {line}")
    return load_run(path)


def reference_one(args):
    """Simulate and store one reference simulation (for the --reference
    pool)."""
    name, simtime, n_seed = args
    regime_run(name, simtime, n_seed)
    return name


def min_isi_steps(result, dt):
    """Shortest ISI of the run, in time steps, over all neurons."""
    i = np.concatenate([result['spE'].i, result['spI'].i + result['NE']])
    k = np.round(np.concatenate([np.asarray(result['spE'].t/second),
                                 np.asarray(result['spI'].t/second)])/dt)
    order = np.lexsort((k, i))
    i, k = i[order], k[order].astype(np.int64)
    same = i[1:] == i[:-1]
    return int(np.diff(k)[same].min()) if same.any() else -1


def indegrees(result, name):
    """Number of inputs of every neuron through the synapses name."""
    return np.bincount(np.asarray(result[name].j),
                       minlength=result['NE'] + result['NI'])


def save_run(path, result, simtime, n_seed, wall_time, shortest):
    """Store the spikes of a run_brunel result (format above). The file is
    written under a temporary name and then renamed, so that an
    interrupted run leaves no partial file."""
    import brian2
    NE, NI = result['NE'], result['NI']
    N = NE + NI
    if N > np.iinfo(np.uint16).max:
        raise ValueError("uint16 neuron indices need N <= 65535")
    dt = float(result['rateE'].clock.dt/second)
    n_steps = len(result['rateE'].t)
    i = np.concatenate([result['spE'].i, result['spI'].i + NE])
    t = np.concatenate([np.asarray(result['spE'].t/second),
                        np.asarray(result['spI'].t/second)])
    k = np.round(t/dt).astype(np.int64)
    order = np.lexsort((i, k))                      # by time step, then neuron
    counts = np.bincount(k, minlength=n_steps)
    tmp = f'{path}.{os.getpid()}.tmp'     # one per process
    with open(tmp, 'wb') as f:
        np.savez_compressed(
            f, i=i[order].astype(np.uint16), counts=counts.astype(np.uint16),
            g=result['g'], eta=result['eta'], N=N, NE=NE,
            CE=result['CE'], CI=result['CI'], dt=dt, simtime=simtime,
            J_mV=float(result['J']/mV), D_ms=float(result['D']/ms),
            tau_ref_ms=float(result['tau_ref']/ms), n_seed=n_seed,
            wall_time=wall_time, synapse=result['synapse'],
            indegree_E=indegrees(result, 'S_E').astype(np.uint16),
            indegree_I=indegrees(result, 'S_I').astype(np.uint16),
            min_isi_steps=shortest,
            simulator='brian2', brian2_version=brian2.__version__)
    os.replace(tmp, path)


def load_run(path):
    """A stored run as the plain data of network.brian_data.brunel_data
    (trains_E, trains_I, dt, t_end, rate, g, eta, J in mV, D in s, CE, CI),
    plus n_seed and simulator. The synapses are not stored, so there are no
    synapses_E and synapses_I (measures.LFP.lfp_proxy needs a simulated
    run)."""
    from sync_reg_toolbox.network.brian_data import network_rate
    with np.load(path) as f:
        data = {key: f[key] for key in f.files}
    dt = float(data['dt'])
    NE, N = int(data['NE']), int(data['N'])
    counts = data['counts'].astype(np.int64)
    n_steps = len(counts)
    k = np.repeat(np.arange(n_steps), counts)
    i = data['i'].astype(np.int32)

    def population(cells, offset, n):
        """Spike trains (s) and rate (Hz) of the n neurons in cells."""
        order = np.lexsort((k[cells], i[cells]))     # by neuron, then time
        cell, step = i[cells][order] - offset, k[cells][order]
        trains = np.split(step*dt, np.searchsorted(cell, np.arange(1, n)))
        rate = np.bincount(k[cells], minlength=n_steps)/(n*dt)
        return trains, rate

    trains_E, rate_E = population(i < NE, 0, NE)
    trains_I, rate_I = population(i >= NE, NE, N - NE)
    return dict(trains_E=trains_E, trains_I=trains_I, dt=dt,
                t_end=float(np.arange(n_steps)[-1]*dt) + dt,
                rate=network_rate(rate_E, rate_I, NE, N - NE),
                g=float(data['g']), eta=float(data['eta']),
                J=float(data['J_mV']), D=float(data['D_ms'])*1e-3,
                CE=int(data['CE']), CI=int(data['CI']),
                n_seed=int(data['n_seed']),
                simulator=str(data['simulator']))


def run_one(args):
    """Simulate and store one (g, eta) run; returns a line for the log."""
    g, eta, simtime, D, n_seed, path = args
    from sync_reg_toolbox.network.run_brunel import run_brunel
    t0 = time.time()
    try:
        result = run_brunel(g, eta, simtime*second, D=D*ms, n_seed=n_seed)
        wall_time = time.time() - t0
        dt = float(result['rateE'].clock.dt/second)
        shortest = min_isi_steps(result, dt)
        # a neuron cannot spike while refractory: the shortest ISI is
        # tau_ref/dt steps (see run_brunel)
        if 0 <= shortest < int(round(float(result['tau_ref']/second)/dt)):
            raise RuntimeError(f"ISI of {shortest} steps, shorter than the "
                               f"refractory period")
        save_run(path, result, simtime, n_seed, wall_time, shortest)
        n_spikes = len(result['spE'].i) + len(result['spI'].i)
        kE = indegrees(result, 'S_E')
        return (f"g = {g:.1f}, eta = {eta:.1f}: {n_spikes} spikes, "
                f"C_E = {kE.mean():.0f} +- {kE.std():.0f}, shortest ISI "
                f"{shortest} steps, {wall_time:.0f} s")
    except Exception as error:              # log it and go on with the grid
        return f"g = {g:.1f}, eta = {eta:.1f}: FAILED ({error!r})"


def run_grid(g_values, eta_values, simtime, out_dir, n_seed, D=2.0, jobs=1):
    """Simulate every (g, eta) pair not yet stored in out_dir, with delay
    D (ms), jobs runs at a time."""
    os.makedirs(out_dir, exist_ok=True)
    pairs = [(g, eta) for g in g_values for eta in eta_values]
    todo = [(g, eta, simtime, D, n_seed, run_path(out_dir, g, eta))
            for g, eta in pairs
            if not os.path.exists(run_path(out_dir, g, eta))]
    print(f"{len(pairs) - len(todo)} of {len(pairs)} runs already stored, "
          f"{len(todo)} to go", flush=True)
    start = time.time()
    if jobs == 1:
        lines = map(run_one, todo)
    else:
        pool = multiprocessing.get_context('spawn').Pool(jobs,
                                                         maxtasksperchild=1)
        lines = pool.imap_unordered(run_one, todo)
    for n, line in enumerate(lines, 1):
        print(f"[{n}/{len(todo)}] {line} "
              f"(total {(time.time() - start)/60:.0f} min)", flush=True)
    if jobs != 1:
        pool.close()
        pool.join()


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
        description='20 x 20 (g, eta) grid of simulations of the Brunel '
                    'network')
    parser.add_argument('--simtime', type=float, default=5.5,
                        help='simulated time per run (s), default 5.5')
    parser.add_argument('--seed', type=int, default=12345,
                        help='seed of every run, default 12345')
    parser.add_argument('--delay', type=float, default=2.0,
                        help='synaptic delay D (ms), default 2')
    parser.add_argument('--jobs', type=int, default=1,
                        help='runs in parallel, default 1')
    parser.add_argument('--out', default=None,
                        help=f'output folder, default {OUT_DIR}_D<D>')
    parser.add_argument('--reference', action='store_true',
                        help=f'only the reference simulations (REGIMES), '
                             f'stored in {REFERENCE_DIR}')
    args = parser.parse_args()
    if args.reference:
        from sync_reg_toolbox.network.run_brunel import REGIMES
        todo = [(name, args.simtime, args.seed) for name in REGIMES]
        with multiprocessing.get_context('spawn').Pool(
                min(args.jobs, len(todo)), maxtasksperchild=1) as pool:
            for name in pool.imap_unordered(reference_one, todo):
                print(f"reference simulation {name} stored in "
                      f"{reference_path(name)}", flush=True)
        raise SystemExit
    out = args.out or grid_dir(args.delay)
    # a resumed grid must not mix delays or durations
    stored = glob.glob(os.path.join(out, 'g*_eta*.npz'))
    if stored:
        with np.load(stored[0]) as f:
            if not np.isclose(float(f['D_ms']), args.delay):
                raise SystemExit(f"{out} holds runs with D = "
                                 f"{float(f['D_ms']):g} ms; use another --out")
            if not np.isclose(float(f['simtime']), args.simtime):
                raise SystemExit(f"{out} holds runs of "
                                 f"{float(f['simtime']):g} s; use another --out")
    run_grid(G_VALUES, ETA_VALUES, args.simtime, out, args.seed, args.delay,
             args.jobs)
    write_summary(out)
