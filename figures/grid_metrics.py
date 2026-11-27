# Measures of every run of a (g, eta) grid (network/grid.py), read by the
# grid figures (fig_grid_regimes.py, fig_grid_sttc_entropy.py,
# fig_grid_lv_sttc.py, fig_measure_space.py). With the settings of
# settings.py, from T_START on:
#   rate        mean firing rate of the network (Hz)
#   cv, cv2, lv mean CV_ISI, CV2 and L_V of the neurons (regularity)
#   f_peak      dominant frequency of the network rate
#   plv         phase locking of the neurons to the network rhythm: the
#               square root of their mean PPC (measures.PPC, own spikes left
#               out of the rate; phases in f_peak +- HALF_BAND), an estimate
#               of the PLV without the bias of neurons with few spikes
#   se          spectral entropy of the network rate in ENTROPY_RANGE
#   power       fraction of the power of the network rate in F_PEAK_RANGE
#               that lies in the band f_peak +- HALF_BAND: small for a flat
#               spectrum, 1 when one rhythm holds all the power
#   sttc, rho   mean STTC and Pearson correlation of N_PAIRS random pairs
#               of excitatory neurons (window and bin STTC_DELTA)
# Runs with a mean rate below RATE_Q are quiescent and get no other measure.
#
# The measures are computed once and stored in metrics.csv in the grid's
# folder; read_metrics reads them, and fine_map interpolates them between
# the grid points.
#
# Run from the repository root:
#   python figures/grid_metrics.py                     (GRID_DIR, D = 2 ms)
#   python figures/grid_metrics.py --grid data/grid    (D = 1.5 ms)
# Writes metrics.csv in the grid's folder (--recompute: again).

import argparse
import csv
import glob
import os
from multiprocessing import Pool

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt

from settings import GRID_DIR

FIELDS = ['g', 'eta', 'rate', 'cv', 'cv2', 'lv', 'f_peak', 'plv', 'se',
          'power', 'sttc', 'rho']
RATE_Q = 0.1               # Hz, quiescent below this mean rate

FINE = 400                 # points per axis of the interpolated maps
G_LIM, ETA_LIM = (0, 8), (0, 4)


# --- measures of every run --------------------------------------------------

def metrics_path(grid_dir):
    return os.path.join(grid_dir, 'metrics.csv')


def run_metrics(path):
    """The measures (FIELDS) of one stored run."""
    from measures.CV2 import cv2_population
    from measures.FR import mean_firing_rate
    from measures.ISI_CV import isi_cv_population
    from measures.LV import lv_population
    from measures.PPC import ppc_population
    from measures.STTC import sttc_pairs
    from measures.pearson import pearson_pairs
    from measures.spectral_entropy import spectral_entropy
    from network.grid import load_run
    from settings import (EDGE, ENTROPY_RANGE, F_PEAK_RANGE, N_PAIRS, SEED,
                          STTC_DELTA, T_START, network_psd, phase_band)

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
    in_band = (f >= band[0]) & (f <= band[1])
    row['power'] = S[in_band].sum() / S[in_range].sum()
    ppc = ppc_population(trains, dt, T_START, t_end, band, edge=EDGE)
    row['plv'] = np.sqrt(max(np.nanmean(ppc), 0))
    row['sttc'] = np.nanmean(sttc_pairs(data['trains_E'], STTC_DELTA, T_START,
                                        t_end, N_PAIRS, SEED, dt))
    row['rho'] = np.nanmean(pearson_pairs(data['trains_E'], STTC_DELTA,
                                          T_START, t_end, N_PAIRS, SEED, dt))
    return row


def compute_metrics(grid_dir, processes=4):
    paths = sorted(glob.glob(os.path.join(grid_dir, 'g*_eta*.npz')))
    with Pool(processes) as pool:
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


def read_metrics(grid_dir):
    """The measures of every run of a grid, {field: array}; computed first
    if metrics.csv is missing."""
    if not os.path.exists(metrics_path(grid_dir)):
        compute_metrics(grid_dir)
    with open(metrics_path(grid_dir)) as f:
        rows = list(csv.DictReader(f))
    return {key: np.array([float(row[key]) for row in rows]) for key in FIELDS}


def suffix(grid_dir):
    """Suffix of the figure files of a grid: '' for GRID_DIR, else the end
    of the folder name (e.g. '_D1.5' for data/grid_D1.5)."""
    if os.path.normpath(grid_dir) == os.path.normpath(GRID_DIR):
        return ''
    name = os.path.basename(os.path.normpath(grid_dir))
    return '_' + (name[len('grid_'):] if name.startswith('grid_') else name)


def grid_delay(grid_dir):
    """Synaptic delay D (ms) of the runs of a grid."""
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
        description='measures of every run of a (g, eta) grid, stored in '
                    'metrics.csv')
    parser.add_argument('--recompute', action='store_true',
                        help='compute the measures again')
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--grid', default=GRID_DIR,
                        help=f'folder of the grid, default {GRID_DIR}')
    args = parser.parse_args()
    if args.recompute or not os.path.exists(metrics_path(args.grid)):
        compute_metrics(args.grid, args.processes)
    m = read_metrics(args.grid)
    print(f"{len(m['g'])} runs, D = {grid_delay(args.grid):g} ms, "
          f"{np.sum(m['rate'] < RATE_Q)} quiescent; measures in "
          f"{metrics_path(args.grid)}")
