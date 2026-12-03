# sync_reg_measures

The toolbox sync_reg_measures brings together measures of regularity and synchrony of
spiking neurons, with the aim of making them easy to learn and to use
before moving on to larger toolboxes such as Elephant or PySpike. Each
measure is implemented in a short NumPy module whose code follows the
equation it computes, and each module opens with a guide to the measure:
what it captures, its equation, how to call it, and what to watch for when
interpreting it. The measures work on plain arrays of spike times or
signals, so they apply to simulated and recorded data alike. They cover
five levels of description: single neurons, pairs of spike trains,
time-resolved dissimilarity between spike trains, populations, and
continuous population signals.

A network of excitatory and inhibitory neurons (Brunel 2000), simulated
with [Brian 2](https://brian2.readthedocs.io), serves as the worked
example. To read the guide of a measure, open its module or run
`help(measures.<module>)`.

## Setup

The code needs Python with Brian 2, NumPy, SciPy and Matplotlib.
`environment.yml` lists them with the versions the code was run and
validated with (Python 3.14), together with a C++ compiler for Brian 2 and
the packages the validation compares against.

With [micromamba](https://mamba.readthedocs.io), from the repository root:

```bash
micromamba create -p ./.micromamba -f environment.yml
micromamba run -p ./.micromamba pip install --no-deps spynal==0.1.5 neurolib==0.6.2
micromamba run -p ./.micromamba pip install -e .
```

The second command adds two validation references, Spynal and neurolib,
without their dependencies, which the functions used here do not need
(see `validation/README.md`). The third installs the repository in
editable mode, so that `measures`, `helpers` and `network` can be imported
from any script or notebook, and changes to the code take effect without
reinstalling. Without micromamba, `pip install -e .` in any Python 3.10+
environment installs the repository with Brian 2, NumPy, SciPy and
Matplotlib, at their latest versions and without the validation packages.
Without a C++ compiler, Brian 2 generates NumPy code instead of C++. Run
scripts inside the environment, so that Brian 2 finds the compiler:

```bash
micromamba run -p ./.micromamba python validation/run_validation.py
```

or activate it first with `micromamba activate ./.micromamba`. Run
the scripts in `figures/` from the repository root: the grid figures read
the grid from `data/` by a relative path. For Jupyter, register the environment as a kernel:

```bash
micromamba run -p ./.micromamba python -m ipykernel install --user --name sync_reg_measures
```

## Repository layout

```
measures/                   one module per measure (or family of measures), each
                            with its guide; plain NumPy
helpers/                    code shared by the measures: windows and bins of spike
                            times (time_grid.py), populations of spike trains
                            (trains.py) and signal processing (signals.py)
network/run_brunel.py       the Brunel network in Brian 2, and REGIMES, its four
                            anchor regimes (SR, AR, AI, SI)
network/brian_data.py       the Brian 2 output of run_brunel as plain arrays
network/grid.py             a 20 x 20 grid of runs over (g, eta), stored in data/grid_D2/,
                            and the anchor regimes, stored in data/anchors/
validation/                 every measure compared with established packages and
                            with theory; see validation/README.md
figures/                    one script per figure, and settings.py, the settings they
                            share (see Figures below); the figures go to
                            figures/output/
environment.yml             the environment, with the version of every package
pyproject.toml              package metadata for pip install -e .
```

## Quick start

The measures take plain arrays: a population is a list of spike-time
arrays, one per neuron, and a signal is an array sampled every dt.

```python
import numpy as np
from measures.CV2 import cv2, cv2_population
from measures.STTC import sttc_pairs
from measures.pop_rate import binned_rate
from measures.PSD import psd
from measures.spectral_entropy import spectral_entropy

# 100 independent Poisson neurons at 20 Hz, for 10 s
rng = np.random.default_rng(0)
T = 10.0
trains = [np.sort(rng.uniform(0, T, rng.poisson(20 * T))) for _ in range(100)]

cv2(trains[0])                  # one neuron: about 1, irregular
cv2_population(trains)          # one value per neuron
sttc_pairs(trains, delta_t=5e-3, t_start=0, t_end=T, seed=1)   # about 0
t, r = binned_rate(trains, bin_size=1e-3, t_start=0, t_end=T)
f, S = psd(r, dt=1e-3, segment_length=1.0)
spectral_entropy(f, S)          # close to 1: flat spectrum, no rhythm
```

On the Brunel network, `brunel_data` turns the Brian 2 output of
`run_brunel` into the same form:

```python
from network.run_brunel import run_brunel, REGIMES
from network.brian_data import brunel_data
from measures.FR import mean_firing_rate
from measures.ISI_CV import isi_cv_population
from measures.PLV import plv_population

data = brunel_data(run_brunel(**REGIMES['AI']))  # g = 6, eta = 1.8, D = 2 ms, 5.5 s, N = 12500
trains_E, t_end = data['trains_E'], data['t_end']  # one spike-time array (s) per E neuron

rate_E = mean_firing_rate(trains_E, 0.5, t_end)    # Hz, transient dropped
cv_E = isi_cv_population(trains_E, t_start=0.5)    # one value per neuron
plv_i = plv_population(data['trains_E'] + data['trains_I'], data['rate'],
                       data['dt'], 0.5, t_end, freq_band=(80, 140))
                                                   # PLV per neuron, whole network
```

## Measures

Times are in seconds and frequencies in Hz. `t_start` and `t_end` select
the observation window, e.g. to leave out an initial transient. A
population is a list of spike-time arrays, one per neuron: `trains[i]`
holds the spike times of neuron i, and a silent neuron has an empty array.
The names of the functions say what they take: one spike train
(`cv2(ts)`), two trains (`sttc(ts_a, ts_b, ...)`), a population with one
value per neuron (`*_population`), random pairs of a population
(`*_pairs`), or a whole population or signal (`binned_rate`, `psd`, ...).
Measures that are undefined for a neuron return NaN, so summarize with
`np.nanmean` or `np.nanmedian`. The regularity measures (CV_ISI, CV₂,
L_V) are NaN for a neuron with fewer than 20 spikes in the window
(`MIN_SPIKES` in `helpers/trains.py`; `min_spikes=` changes it per call).

| Level | Measure | Module | Main functions |
|---|---|---|---|
| (i) single neuron | Firing rate (per neuron and mean) | `FR.py` | `firing_rate`, `firing_rate_population`, `mean_firing_rate` |
| | ISI distribution (per neuron or pooled) | `ISI_hist.py` | `isis`, `pooled_isis`, `isi_histogram` |
| | CV of interspike intervals | `ISI_CV.py` | `isi_cv`, `isi_cv_population` |
| | Local coefficient of variation CV₂ | `CV2.py` | `cv2`, `cv2_population` |
| | Local variation L_V | `LV.py` | `lv`, `lv_population` |
| | Fano factor of spike counts F(w) | `FF.py` | `fano_factor`, `fano_factor_population` |
| (ii) pairwise | Cross-correlogram R_ij(τ) | `cross_correlation.py` | `cross_correlogram`, `cross_correlogram_pairs` |
| | Binned Pearson correlation | `pearson.py` | `pearson`, `pearson_pairs` |
| | Spike-time tiling coefficient | `STTC.py` | `sttc`, `sttc_pairs` |
| | Victor–Purpura distance | `victor_purpura.py` | `victor_purpura`, `victor_purpura_pairs` |
| | van Rossum distance | `van_rossum.py` | `van_rossum`, `van_rossum_pairs` |
| (iii) time-resolved | ISI-distance (profile and time average) | `spike_distances.py` | `isi_profile`, `isi_distance`, `isi_distance_pairs` |
| | SPIKE-distance (profile and time average) | `spike_distances.py` | `spike_profile`, `spike_distance`, `spike_distance_pairs` |
| (iv) population | Binned population rate | `pop_rate.py` | `binned_rate` |
| | Kernel-smoothed population rate (Gaussian) | `pop_rate_kernel.py` | `kernel_rate` |
| | Synchrony index χ (spikes or membrane potentials) | `synchrony_index.py` | `synchrony_index`, `synchrony_index_signals`, `synchrony_index_voltage` |
| | Kuramoto order parameter (phases interpolated between spikes) | `kuramoto.py` | `kuramoto_order`, `kuramoto_profile`, `neuron_phase` |
| | Autocovariance and oscillation period | `autocovariance.py` | `autocovariance`, `oscillation_period` |
| | Power spectral density (Welch, multitaper) | `PSD.py` | `psd`, `multitaper_psd` |
| | Dominant oscillation frequency f_peak | `PSD.py` | `peak_frequency` |
| | Spectral entropy | `spectral_entropy.py` | `spectral_entropy` |
| | Spike-to-population PLV | `PLV.py` | `plv_population` |
| | Spike-to-population pairwise phase consistency (PPC) | `PPC.py` | `ppc_population`, `ppc_population_exact`, `spike_phases_population`, `ppc_pairs` |
| (v) continuous signals | LFP proxy (filtered spikes, synaptic currents, smoothed rate) | `LFP.py` | `phenomenological_lfp`, `lfp_proxy`, `lfp_rate_proxy` |
| | Coherence and cross-spectrum | `coherence.py` | `coherence`, `cross_spectrum` |
| | Continuous-signal PLV | `PLV.py` | `plv_signal_pair`, `plv_signals` |

## The network

`run_brunel(g=5.0, eta=2.0, simtime=5.5*second, N=12500, epsilon=0.1,
J=0.1*mV, D=1.5*ms, *, n_seed=12345, record_v=False, v_fraction=0.02,
connectivity='bernoulli')` simulates N leaky integrate-and-fire neurons
(80% excitatory) with random connectivity (probability epsilon),
transmission delay D, relative inhibition g, and external Poisson drive
eta = nu_ext / nu_thr.

### The (g, eta) grid

`network/grid.py` simulates the network on a 20 × 20 grid covering the
phase diagram of Brunel (2000), Fig. 2: g = 0.4, 0.8, …, 8 and
η = 0.2, 0.4, …, 4. All runs use the same synapses and initial potentials
(seed 12345) and otherwise the defaults (5.5 s, N = 12500), with D = 2 ms,
the delay of Brunel's Fig. 2C. `--jobs` runs several at a time:

```bash
micromamba run -p ./.micromamba python network/grid.py --jobs 4
```

Each run goes to its own file, `data/grid_D2/g<g>_eta<eta>.npz`, with the
neuron of each spike in time order, the number of spikes in each time
step, the in-degrees and the shortest ISI of the run (checked against the
refractory period). Runs already stored are skipped, so an interrupted
grid resumes where it stopped, and `data/grid_D2/summary.csv` lists the
mean E and I rates of every run. `load_run` turns a stored run into the plain
data of `brunel_data` (without the synapses), and `regime_run(name)`
returns an anchor regime in the same form. Each anchor is simulated once
and stored in `data/anchors/<name>.npz`; later calls, and every figure
(`simulate` in `figures/settings.py`), load it instead of simulating again
(about 1 s instead of 1–4 min). A stored anchor whose g, η, D, seed or
duration no longer match `REGIMES` and the settings is simulated again.
To store the four anchors at once:

```bash
micromamba run -p ./.micromamba python network/grid.py --anchors --jobs 4
```

```python
from network.grid import load_run, regime_run
data = load_run('data/grid_D2/g6.0_eta1.8.npz')
data = regime_run('AI')
```

`figures/grid_metrics.py` computes the measures of every run of the grid:
the rate; CV_ISI, CV2 and L_V for regularity; the phase locking of the
neurons to the network rhythm (the square root of their mean PPC) and the
spectral entropy and the oscillatory power of the network rate for
synchrony; and the mean STTC and Pearson correlation of pairs of
excitatory neurons. They are computed once and cached in
`data/grid_D2/metrics.csv`. Every grid script reads the D = 2 ms grid,
`data/grid_D2/` (`GRID_DIR` in `figures/settings.py`).

### Regimes from the maps, and the anchor regimes

`figures/fig_grid_regimes.py` finds the regimes empirically, without
thresholds on the measures: the borders between them are the lines where
the maps of the measures change fastest. The two maps of each axis (CV2
and L_V; PLV and spectral entropy) are smoothed over 2 grid steps and
taken together as a two-color image, and a border is a ridge of its rate
of change (multichannel edge detection). The borders of an axis cut the
plane into pieces, and each piece is named by its own values: the pieces
split in two groups at the widest gap between their medians of the two
maps, irregular where CV2 is higher, synchronous where PLV is higher (so a
weak border inside one regime, e.g. between two SR pieces, does not create
a new region). In each region, the run farthest from every border is
its most representative example; on the D = 2 ms grid these are the AI,
AR and SI anchor regimes (for SI, g = 6.8 and 7.2 at eta = 3.6 are
equally far). The
SR runs farthest from the borders (g <= 2.4) are deterministic, every
neuron firing at a few exact ISIs, so the SR anchor is the run farthest
from the borders among those with noisy volleys (g = 3.2, eta = 1.0).
The four anchors are runs of the grid; all four (`REGIMES`) are marked on
the map. Panels
E and F show how fast the maps of each axis change, and G the regimes.
The script prints the borders and the runs farthest from them. It reads
the cached `metrics.csv`; `--sigma` changes the smoothing.

```bash
micromamba run -p ./.micromamba python figures/fig_grid_regimes.py
```

## Validation

`validation/` checks every measure on synthetic spike trains whose
answer is known, against established packages (Elephant, PySpike,
statsmodels, specparam, antropy, neurolib, Spynal) and against theory. See
`validation/README.md`.

## Figures

Every script in `figures/` makes one figure and writes it as SVG and PDF
to `figures/output/`. The figures share their settings through
`figures/settings.py`: the simulation of the anchor regimes (duration,
seed), the analysis (transient left out, Welch segment, frequency ranges,
STTC window, number of pairs, seed of the random draws) and the plot
style. Changing a value there changes it in every figure.

| Script | Figure |
|---|---|
| `fig_network.py` | the network, what J, −gJ and D mean, and the phase diagram adapted from Brunel (2000), Fig. 2C |
| `fig_regimes.py` | the four anchor regimes: raster, rate, ISI histogram and PSD of the excitatory neurons |
| `fig_isi_measures.py` | distributions of CV, CV₂ and L_V across the excitatory neurons of the four regimes |
| `fig_correlations.py` | mean Pearson ρ and STTC of pairs of excitatory neurons against the time scale Δ (0.1–20 ms) |
| `fig_sr_si_volleys.py` | the volleys of SR and SI: raster and rate, volleys shaded |
| `fig_lfp_proxy.py` | from spikes to a continuous signal in SI: raster, filtered E and I activity, LFP proxy and their PSDs |
| `fig_synchrony_index.py` | synchrony index χ of the E cells against the number N of recorded cells, from the membrane potentials and from the filtered spike trains, in AI and SI, and its limit N → ∞ |
| `fig_coherence.py` | coherence and phase differences between two disjoint groups of excitatory neurons, in AI and SI |
| `fig_ppc.py` | spike-to-population phase locking in the four regimes: PSD and phase band, spike-phase histograms, PPC per neuron, PPC against ISI CV, and the fraction of significantly locked neurons in the data and in two surrogates (segments of the trains shifted; phases from an independent run, stored in `data/anchors/independent/`) |
| `fig_perturbations_E.py`, `fig_perturbations_I.py` | sensitivity of STTC, L_V and spectral entropy to perturbations of the data, in AI and SI, for the E or the I neurons |
| `fig_sttc_pairs_E.py`, `fig_sttc_pairs_I.py` | the mean STTC against the number of pairs it averages, in AI and SI, for the E or the I neurons |
| `fig_grid_regimes.py` | the maps of the measures over the grid, their borders and the regimes (above) |
| `fig_grid_sttc_entropy.py` | STTC against spectral entropy for every run of the grid, colored by regime |
| `fig_grid_lv_sttc.py` | L_V against rate, CV and CV₂ for every run of the grid, colored by STTC |
| `fig_measure_space.py` | the runs of the grid in the space of mean STTC and mean ISI CV (or CV₂), by regime, colored by oscillatory power, for STTC windows of 1, 2 and 5 ms (cached in `data/grid_D2/sttc_delta.csv`); and the STTC terms P and T of the SI and AI anchors against the window |

The grid figures read the measures of `grid_metrics.py` (above).

## References

- Brunel, N. (2000). Dynamics of sparsely connected networks of excitatory
  and inhibitory spiking neurons. *J. Comput. Neurosci.* 8, 183–208.
- Stimberg, M., Brette, R., Goodman, D. F. M. (2019). Brian 2, an intuitive
  and efficient neural simulator. *eLife* 8, e47314.

## Licensing

The source code in this repository is licensed under the MIT License (see [LICENSE](LICENSE)).

Figures, documentation, and other non-code materials in this repository are licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0), unless otherwise stated. For details, see https://creativecommons.org/licenses/by/4.0/. The phase diagram in panel C of `Fig_network` is adapted from Brunel (2000), Fig. 2C, and is excluded from this license.
