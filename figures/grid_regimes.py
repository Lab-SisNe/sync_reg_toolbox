# Measures of every run of a (g, eta) grid (network/grid.py),
# for the maps of figures/grid_gradient.py: two for each axis of Brunel's
# classification,
#   regularity  CV2 (measures/CV2.py) and LV (measures/LV.py) of every
#               neuron, averaged: ~0 for clock-like firing, ~1 for Poisson
#   synchrony   PLV of every neuron's spikes to the phase of the network
#               rate (measures/PLV.py), in a band around the dominant
#               frequency of the rate (measures/PSD.py), corrected for the
#               chance level of neurons with few spikes (below); and the
#               spectral entropy of the rate (measures/spectral_entropy.py)
#               from 5 Hz to the Nyquist frequency: 1 for a flat spectrum,
#               lower when the power concentrates in a rhythm
# and the mean rate, the mean ISI CV and the dominant frequency of the
# network rate. Runs with a mean rate below RATE_Q are quiescent (Q) and
# get no other measure.
#
# Chance correction of the PLV: M random spike phases give PLV ~
# sqrt(pi / 4M), so neurons with few spikes look locked. Each neuron's
# PLV_i^2 is replaced by the unbiased (M PLV_i^2 - 1) / (M - 1) (the
# pairwise phase consistency), averaged over neurons, and the square root
# of the average is the network PLV (0 without locking, at any rate).
#
# The measures of every run are computed once (a few minutes on 4
# processes) and stored in metrics.csv in the grid's folder; read_metrics
# reads them, and fine_map interpolates them between the grid points.
#
# Run from the repository root:
#   python figures/grid_regimes.py                            (D = 1.5 ms)
#   python figures/grid_regimes.py --grid data/grid_D2        (D = 2 ms)
# Writes metrics.csv in the grid's folder (--recompute: again).

import argparse
import csv
import glob
import os
import sys
from functools import partial
from multiprocessing import Pool

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

GRID_DIR = 'data/grid'
FIELDS = ['g', 'eta', 'rate', 'cv', 'cv2', 'lv', 'f_peak', 'plv', 'plv_raw',
          'chance', 'se_1k', 'se_5k']

T_START = 0.2              # s, transient left out
F_RANGE = (5, 3500)        # Hz, where the dominant frequency is looked for
                           # (its band, up to 3500*BAND, stays below the
                           # Nyquist frequency of 5 kHz)
BAND = np.sqrt(2)          # PLV band: f_peak / BAND .. f_peak * BAND
RATE_Q = 0.1               # Hz, quiescent below this mean rate

FINE = 400                 # points per axis of the interpolated maps
G_LIM, ETA_LIM = (0, 8), (0, 4)


# --- measures of every run ------------------------------------------------

def metrics_path(grid_dir, t_start=T_START):
    """metrics.csv, or metrics_t<t_start>.csv for another transient."""
    name = ('metrics.csv' if t_start == T_START
            else f'metrics_t{t_start:g}.csv')
    return os.path.join(grid_dir, name)


def run_metrics(path, t_start=T_START):
    """Rate, mean ISI CV, CV2 and LV, dominant frequency, PLV and spectral
    entropy of one stored run, after the transient t_start (s)."""
    from brian2 import second
    from network.grid import load_run
    from measures.CV2 import cv2_monitor
    from measures.ISI_CV import isi_cv_monitor
    from measures.LV import lv_monitor
    from measures.PLV import network_spikes, plv, population_signal
    from measures.PSD import peak_frequency, psd
    from measures.spectral_entropy import spectral_entropy
    from time_grid import in_window

    result = load_run(path)
    spikes = network_spikes(result)
    N = result['NE'] + result['NI']
    y, dt = population_signal(result)
    t_end = len(y)*dt
    t = np.asarray(spikes.t/second)
    M = np.bincount(np.asarray(spikes.i)[in_window(t, t_start, dt=dt)],
                    minlength=N)
    row = dict(g=result['g'], eta=result['eta'],
               rate=M.sum()/(N*(t_end - t_start)))
    row.update({key: np.nan for key in FIELDS if key not in row})
    if row['rate'] < RATE_Q:
        return row

    row['cv'] = np.nanmean(isi_cv_monitor(spikes, N, t_start, t_end, dt))
    row['cv2'] = np.nanmean(cv2_monitor(spikes, N, t_start, t_end, dt))
    row['lv'] = np.nanmean(lv_monitor(spikes, N, t_start, t_end, dt))
    f, S = psd(y[int(round(t_start/dt)):], dt, segment_length=0.4)
    row['se_1k'] = spectral_entropy(f, S, 5, 1000)
    row['se_5k'] = spectral_entropy(f, S, 5, None)
    f_peak = peak_frequency(f, S, *F_RANGE)
    row['f_peak'] = f_peak
    plv_i = plv(result, (f_peak/BAND, f_peak*BAND), t_start, t_end)
    ok = M >= 2
    ppc = (M[ok]*plv_i[ok]**2 - 1)/(M[ok] - 1)
    row['plv'] = np.sqrt(max(np.mean(ppc), 0))
    row['plv_raw'] = np.mean(plv_i[ok])
    row['chance'] = np.mean(np.sqrt(np.pi/(4*M[ok])))
    return row


def compute_metrics(grid_dir, processes=4, t_start=T_START):
    paths = sorted(glob.glob(os.path.join(grid_dir, 'g*_eta*.npz')))
    with Pool(processes) as pool:
        rows = []
        for n, row in enumerate(pool.imap_unordered(
                partial(run_metrics, t_start=t_start), paths), 1):
            rows.append(row)
            print(f"[{n}/{len(paths)}] g = {row['g']:.1f}, eta = "
                  f"{row['eta']:.1f}: CV2 {row['cv2']:.2f}, LV {row['lv']:.2f}, "
                  f"PLV {row['plv']:.2f}, SE {row['se_5k']:.2f}", flush=True)
    rows.sort(key=lambda row: (row['g'], row['eta']))
    with open(metrics_path(grid_dir, t_start), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_metrics(grid_dir, t_start=T_START):
    with open(metrics_path(grid_dir, t_start)) as f:
        rows = list(csv.DictReader(f))
    return {key: np.array([float(row[key]) for row in rows]) for key in FIELDS}


def grid_delay(grid_dir):
    """Synaptic delay D (ms) of the runs of a grid."""
    path = glob.glob(os.path.join(grid_dir, 'g*_eta*.npz'))[0]
    with np.load(path) as f:
        return float(f['D_ms'])


# --- interpolated maps ----------------------------------------------------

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
        description='CV2, LV, PLV and spectral entropy of every run of a '
                    '(g, eta) grid, stored in metrics.csv')
    parser.add_argument('--recompute', action='store_true',
                        help='compute the measures again')
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--grid', default=GRID_DIR,
                        help=f'folder of the grid, default {GRID_DIR}')
    parser.add_argument('--t-start', type=float, default=T_START,
                        help=f'transient left out (s), default {T_START:g}; '
                             'other values write metrics_t<t>.csv')
    args = parser.parse_args()
    path = metrics_path(args.grid, args.t_start)
    if args.recompute or not os.path.exists(path):
        compute_metrics(args.grid, args.processes, args.t_start)
    m = read_metrics(args.grid, args.t_start)
    print(f"{len(m['g'])} runs, D = {grid_delay(args.grid):g} ms, "
          f"{np.sum(m['rate'] < RATE_Q)} quiescent; measures in {path}")
