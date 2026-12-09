"""
Settings shared by the figures
==============================

Every figure takes from here the reference simulations, the analysis
parameters and the plot style: change a value here and every
figure follows. A figure sets its own value only for a parameter that is
the subject of the figure (e.g. the kernel width in fig_synchrony_index.py).

Functions
    simulate(name, **options)
        a reference simulation, run with the settings below, as plain data
    network_psd(data)
        Welch PSD of the whole-network rate after T_START
    phase_band(data)
        f_peak of the network rate and the band where phases are taken
    style(ax), panel_labels(fig, axes, letters), save(fig, name)
        plot style, panel letters and output files
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import second

from sync_reg_toolbox.measures.PSD import peak_frequency, psd
from sync_reg_toolbox.network.brian_data import brunel_data
from sync_reg_toolbox.network.grid import regime_run
from sync_reg_toolbox.network.run_brunel import REGIMES, run_brunel

# --- simulation -----------------------------------------------------------------
SIMTIME = 5.5              # s, duration of every simulation: T_START of
                           # warm-up, then 5 s analysed
NETWORK_SEED = 12345       # seed of the network: synapses, initial potentials
                           # and external drive
ORDER = ('AR', 'AI', 'SI', 'SR')   # order of the regimes in the figures

GRID_DIR = 'data/grid_D2'  # grid of the grid figures
                           # (sync_reg_toolbox/network/grid.py --delay 2)

# --- analysis ---------------------------------------------------------------
T_START = 0.5              # s, initial transient left out of every analysis
# Every PSD is that of a rate sampled every dt = 0.1 ms, the simulation step
# (Nyquist frequency 5 kHz), never of a rate in 1 ms bins (Nyquist 500 Hz,
# below the ~476 Hz of SR and the ~950 Hz rhythms of g < 3)
SEGMENT = 0.5              # s, Welch segment of every PSD (2 Hz resolution)
PSD_F_MAX = 2000           # Hz, upper limit of the frequency axis of the PSDs
F_PEAK_RANGE = (5, 3500)   # Hz, where the dominant frequency is looked for: the
                           # volleys of most SR runs (g < 3) come at 1 to 3.5 kHz
PHASE_BAND = 0.2           # phases are taken in f_peak +- this fraction of it: as
                           # wide, relative to the rhythm, at 100 Hz as at 3 kHz
HALF_BAND = 10.0           # Hz, the oscillatory power is that in f_peak +- HALF_BAND
ENTROPY_RANGE = (10, 3500) # Hz, frequency range of the spectral entropy, up
                           # to the top of F_PEAK_RANGE
STTC_DELTA = 1e-3          # s, STTC coincidence window and Pearson bin
DELTA_SWEEP = np.round(np.linspace(0.1, 20, 51), 1) * 1e-3
                           # s, the same when swept (whole simulation steps)
N_PAIRS = 500              # random pairs of neurons in a pairwise mean
SEED = 0                   # seed of the random draws of the analyses
                           # (pairs, subsamples, perturbations)
EDGE = 0.1                 # s, spikes this close to either end of the window
                           # are left out of the phase measures

# --- plots ------------------------------------------------------------------
COLORS = {'SR': 'k', 'AR': 'C1', 'AI': 'C0', 'SI': 'C3'}
MARKERS = {'AI': 'o', 'AR': '^', 'SI': 's', 'SR': 'D'}
RASTER_START = 0.5         # s, start of the raster and rate windows
FONTSIZE = 8
FORMATS = ('svg', 'pdf')
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')

# text in the SVG files stored as outlines of the font of the PDF files
# (DejaVu Sans), so that it looks the same in every viewer
plt.rcParams.update({'font.size': FONTSIZE, 'axes.labelsize': FONTSIZE,
                     'axes.titlesize': FONTSIZE, 'xtick.labelsize': FONTSIZE,
                     'ytick.labelsize': FONTSIZE, 'legend.fontsize': FONTSIZE,
                     'svg.fonttype': 'path'})


_runs = {}


def simulate(name, **options):
    """The reference simulation name
    (sync_reg_toolbox.network.run_brunel.REGIMES), SIMTIME long with
    NETWORK_SEED, as the plain data of
    sync_reg_toolbox.network.brian_data.brunel_data. Without options, the
    run stored in data/reference/<name>.npz
    (sync_reg_toolbox.network.grid.regime_run: simulated and stored on the
    first call, the synapses left out). options go to run_brunel (e.g.
    record_v=True; they do not change the spikes) and simulate the regime
    again."""
    if options:
        return brunel_data(run_brunel(**REGIMES[name],
                                      simtime=SIMTIME * second,
                                      n_seed=NETWORK_SEED, **options))
    if name not in _runs:
        _runs[name] = regime_run(name, SIMTIME, NETWORK_SEED)
    return _runs[name]


def network_psd(data):
    """(f, S): Welch PSD of the whole-network rate after T_START."""
    k0 = int(round(T_START / data['dt']))
    return psd(data['rate'][k0:], data['dt'], SEGMENT)


def phase_band(data):
    """f_peak, the dominant frequency of the whole-network rate in
    F_PEAK_RANGE, and the band f_peak +- PHASE_BAND f_peak where phases
    are taken."""
    f, S = network_psd(data)
    f_peak = peak_frequency(f, S, *F_PEAK_RANGE)
    return f_peak, ((1 - PHASE_BAND) * f_peak, (1 + PHASE_BAND) * f_peak)


def style(ax):
    for spine in ('right', 'top'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE)


def panel_labels(fig, axes, letters='ABCDEFGH', same_height=False, pad=0.01):
    """A letter at the top left of each panel, outside its tick and axis
    labels; with same_height, all at the height of the tallest panel."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    boxes = [to_fig.transform(ax.get_tightbbox(renderer)) for ax in axes]
    top = max(box[1, 1] for box in boxes)
    for letter, box in zip(letters, boxes):
        fig.text(box[0, 0] - pad, top if same_height else box[1, 1], letter,
                 fontsize=10, fontweight='bold', va='bottom', ha='left')


def save(fig, name):
    """figures/output/<name>.svg and .pdf."""
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in FORMATS:
        path = os.path.join(OUT_DIR, f'{name}.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print('saved', path)
