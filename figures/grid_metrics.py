# Measures of every run of a (g, eta) grid (sync_reg_toolbox/network/grid.py),
# read by the grid figures (fig_grid_regimes.py, fig_measure_space.py). With
# the settings of settings.py, from T_START on:
#   rate        mean firing rate of the network (Hz)
#   cv, cv2, lv mean CV_ISI, CV2 and L_V of the neurons (regularity)
#   f_peak      dominant frequency of the network rate
#   plv         phase locking of the neurons to the network rhythm: the
#               signed square root sgn<PPC> sqrt|<PPC>| of their mean PPC
#               (sync_reg_toolbox.measures.PPC, own spikes left out of the
#               rate; phases in the band of phase_band), an estimate of the
#               PLV without the bias of neurons with few spikes. A negative
#               mean PPC (locking not distinguishable from chance) stays
#               negative, so the order of the runs is that of their mean PPC
#   se          spectral entropy of the network rate in ENTROPY_RANGE
#   power       fraction of the power of the network rate in F_PEAK_RANGE
#               that lies in the band f_peak +- HALF_BAND: small for a flat
#               spectrum, 1 when one rhythm holds all the power
#   sttc, rho   mean STTC and Pearson correlation of N_PAIRS random pairs
#               of excitatory neurons (window and bin STTC_DELTA)
# Runs with a mean rate below RATE_Q are quiescent and get no other measure.
#
# The measures are computed once and stored in metrics.csv in the folder of
# the grid (GRID_DIR of settings.py, the D = 2 ms grid, unless grid_dir
# says otherwise); read_metrics reads them, and fine_map interpolates them
# between the grid points. They are computed only when all 400 runs of the
# grid are stored (sync_reg_toolbox/network/grid.py), and a metrics.csv
# without all of them is refused.
#
# Run from the repository root:
#   python figures/grid_metrics.py
#   python figures/grid_metrics.py --grid data/grid_D2_seed12346   (another
#                                                     grid, e.g. another seed)
# Writes metrics.csv in the folder of the grid (--recompute: again).

import argparse
import csv
import glob
import os
from multiprocessing import Pool

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt

from sync_reg_toolbox.network.grid import ETA_VALUES, G_VALUES, run_path
from settings import GRID_DIR

FIELDS = ['g', 'eta', 'rate', 'cv', 'cv2', 'lv', 'f_peak', 'plv', 'se',
          'power', 'sttc', 'rho']
RATE_Q = 0.1               # Hz, quiescent below this mean rate

FINE = 400                 # points per axis of the interpolated maps
G_LIM, ETA_LIM = (0, 8), (0, 4)


# --- measures of every run --------------------------------------------------

def metrics_path(grid_dir=GRID_DIR):
    return os.path.join(grid_dir, 'metrics.csv')


METRICS_PATH = metrics_path()


def run_metrics(path):
    """The measures (FIELDS) of one stored run."""
    from sync_reg_toolbox.measures.CV2 import cv2_population
    from sync_reg_toolbox.measures.FR import mean_firing_rate
    from sync_reg_toolbox.measures.ISI_CV import isi_cv_population
    from sync_reg_toolbox.measures.LV import lv_population
    from sync_reg_toolbox.measures.PPC import ppc_population
    from sync_reg_toolbox.measures.STTC import sttc_pairs
    from sync_reg_toolbox.measures.pearson import pearson_pairs
    from sync_reg_toolbox.measures.spectral_entropy import spectral_entropy
    from sync_reg_toolbox.network.grid import load_run
    from settings import (EDGE, ENTROPY_RANGE, F_PEAK_RANGE, HALF_BAND,
                          N_PAIRS, SEED, STTC_DELTA, T_START, network_psd,
                          phase_band)

    data = load_run(path)
    trains = data['trains_E'] + data['trains_I']
    dt, t_end = data['dt'], data['t_end']
    row = {key: np.nan for key in FIELDS}
    row.update(g=data['g'], eta=data['eta'],
               rate=mean_firing_rate(trains, T_START, t_end, dt))
    if row['rate'] < RATE_Q:
        return row

    row['cv'] = np.nanmean(isi_cv_population(trains, T_START, dt=dt))
    row['cv2'] = np.nanmean(cv2_population(trains, T_START, dt=dt))
    row['lv'] = np.nanmean(lv_population(trains, T_START, dt=dt))
    f, S = network_psd(data)
    row['se'] = spectral_entropy(f, S, *ENTROPY_RANGE)
    row['f_peak'], band = phase_band(data)
    in_range = (f >= F_PEAK_RANGE[0]) & (f <= F_PEAK_RANGE[1])
    in_band = np.abs(f - row['f_peak']) <= HALF_BAND
    row['power'] = S[in_band].sum() / S[in_range].sum()
    ppc = ppc_population(trains, dt, T_START, t_end, band, edge=EDGE)
    mean_ppc = np.nanmean(ppc)
    row['plv'] = np.sign(mean_ppc) * np.sqrt(np.abs(mean_ppc))
    row['sttc'] = np.nanmean(sttc_pairs(data['trains_E'], STTC_DELTA, T_START,
                                        t_end, N_PAIRS, SEED, dt))
    row['rho'] = np.nanmean(pearson_pairs(data['trains_E'], STTC_DELTA,
                                          T_START, t_end, N_PAIRS, SEED, dt))
    return row


def grid_paths(grid_dir=GRID_DIR):
    """The files of the 20 x 20 runs of the grid
    (sync_reg_toolbox/network/grid.py)."""
    return [run_path(grid_dir, g, eta) for g in G_VALUES for eta in ETA_VALUES]


def compute_metrics(processes=2, grid_dir=GRID_DIR):
    """The measures of every run, written to metrics.csv; only from the
    whole grid, so that the grid figures never read part of it."""
    paths = grid_paths(grid_dir)
    missing = [path for path in paths if not os.path.exists(path)]
    if missing:
        raise RuntimeError(f"{len(missing)} of the {len(paths)} runs of the "
                           f"grid are not in {grid_dir} (e.g. {missing[0]}); "
                           f"run sync_reg_toolbox/network/grid.py first")
    # a fresh worker per run: a run of high rate takes up to 3.5 GB
    with Pool(processes, maxtasksperchild=1) as pool:
        rows = []
        for n, row in enumerate(pool.imap_unordered(run_metrics, paths), 1):
            rows.append(row)
            print(f"[{n}/{len(paths)}] g = {row['g']:.1f}, eta = "
                  f"{row['eta']:.1f}: CV2 {row['cv2']:.2f}, LV {row['lv']:.2f}, "
                  f"PLV {row['plv']:.2f}, SE {row['se']:.2f}, "
                  f"STTC {row['sttc']:.2f}", flush=True)
    rows.sort(key=lambda row: (row['g'], row['eta']))
    with open(metrics_path(grid_dir), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_metrics(grid_dir=GRID_DIR):
    """The measures of every run of the grid, {field: array}; computed first
    if metrics.csv is missing. A metrics.csv without every run of the grid
    is refused."""
    path = metrics_path(grid_dir)
    if not os.path.exists(path):
        compute_metrics(grid_dir=grid_dir)
    with open(path) as f:
        rows = list(csv.DictReader(f))
    n_runs = len(G_VALUES) * len(ETA_VALUES)
    if len(rows) != n_runs:
        raise RuntimeError(f"{path} has {len(rows)} of the {n_runs} "
                           f"runs of the grid; with the whole grid in "
                           f"{grid_dir}, run figures/grid_metrics.py "
                           f"--grid {grid_dir} --recompute")
    return {key: np.array([float(row[key]) for row in rows]) for key in FIELDS}


def grid_delay(grid_dir=GRID_DIR):
    """Synaptic delay D (ms) of the runs of the grid."""
    path = glob.glob(os.path.join(grid_dir, 'g*_eta*.npz'))[0]
    with np.load(path) as f:
        return float(f['D_ms'])


# --- interpolated maps ------------------------------------------------------

def as_grid(m, values):
    """values (one per run) as a 2D array, rows = eta, columns = g."""
    G, E = np.unique(m['g']), np.unique(m['eta'])
    grid = np.full((len(E), len(G)), np.nan)
    grid[np.searchsorted(E, m['eta']), np.searchsorted(G, m['g'])] = values
    return G, E, grid


def fine_map(m, values, method='linear'):
    """values interpolated on a FINE x FINE grid over G_LIM x ETA_LIM
    (rows = eta). Quiescent runs (NaN) take the value of the nearest run
    first, and points outside the grid the value at its edge."""
    G, E, grid = as_grid(m, values)
    nearest = distance_transform_edt(np.isnan(grid), return_distances=False,
                                     return_indices=True)
    interp = RegularGridInterpolator((E, G), grid[tuple(nearest)],
                                     method=method)
    gg, ee = np.meshgrid(np.clip(np.linspace(*G_LIM, FINE), G[0], G[-1]),
                         np.clip(np.linspace(*ETA_LIM, FINE), E[0], E[-1]))
    return interp(np.stack([ee, gg], axis=-1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='measures of every run of the (g, eta) grid, stored '
                    'in metrics.csv')
    parser.add_argument('--recompute', action='store_true',
                        help='compute the measures again')
    parser.add_argument('--processes', type=int, default=2)
    parser.add_argument('--grid', default=GRID_DIR,
                        help=f'folder of the grid, default {GRID_DIR}')
    args = parser.parse_args()
    if args.recompute or not os.path.exists(metrics_path(args.grid)):
        compute_metrics(args.processes, args.grid)
    m = read_metrics(args.grid)
    print(f"{len(m['g'])} runs, D = {grid_delay(args.grid):g} ms, "
          f"{np.sum(m['rate'] < RATE_Q)} quiescent; measures in "
          f"{metrics_path(args.grid)}")
