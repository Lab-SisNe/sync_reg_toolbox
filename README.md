# sync_reg_measures

sync_reg_measures brings together measures of regularity and synchrony of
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

The code needs Python 3.12 with Brian 2, NumPy, SciPy and Matplotlib. A C++
compiler is optional: without one, Brian 2 generates NumPy code instead of
C++.

With [micromamba](https://mamba.readthedocs.io), from the repository root:

```bash
micromamba create -p ./.micromamba -c conda-forge python=3.12 brian2 numpy scipy matplotlib ipykernel cxx-compiler
micromamba run -p ./.micromamba pip install -e .
```

The second command installs the repository in editable mode, so that
`measures`, `helpers` and `network` can be imported from any script or
notebook, and changes to the code take effect without reinstalling. Run
scripts inside the environment, so that Brian 2 finds the compiler:

```bash
micromamba run -p ./.micromamba python validation/run_validation.py
```

or activate it first with `micromamba activate ./.micromamba`. Run
`figures/grid_regimes.py` and `figures/grid_gradient.py` from the
repository root, since they read the grid from `data/grid/` by a relative
path. For Jupyter, register the environment as a kernel:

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
network/grid.py             a 20 x 20 grid of runs over (g, eta), stored in data/grid/
validation/                 every measure compared with established packages and
                            with theory; see validation/README.md
figures/                    the figure scripts (see Figures below); the figures go
                            to figures/output/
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

data = brunel_data(run_brunel(**REGIMES['AI']))  # g = 6, eta = 1.8, D = 2 ms, 2 s, N = 12500
trains_E, t_end = data['trains_E'], data['t_end']  # one spike-time array (s) per E neuron

rate_E = mean_firing_rate(trains_E, 0.2, t_end)    # Hz, transient dropped
cv_E = isi_cv_population(trains_E, t_start=0.2)    # one value per neuron
plv_i = plv_population(data['trains_E'] + data['trains_I'], data['rate'],
                       data['dt'], 0.2, t_end, freq_band=(80, 140))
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
Measures that are undefined for a neuron (e.g. with fewer than 3 spikes)
return NaN, so summarize with `np.nanmean` or `np.nanmedian`.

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

### Spikes on window and bin edges

Spike times from a simulation lie on a grid of step dt (0.1 ms in
`run_brunel`), so spikes often fall exactly on the edge of a window or a
bin, pairs of spikes are often exactly Δ apart, and ISIs often equal a
whole number of bins. The measures settle these cases by their definition:
a spike on t_start is in the window and one on t_end is not, a spike (or
an ISI) on a bin edge is in the bin that starts there, and STTC counts
spikes exactly Δ apart as coincident.

Float rounding puts a time on an edge slightly on either side of it
(900 × 0.3 ms is stored as 0.26999999999999996, below 0.27). All measures
handle this the same way (`helpers/time_grid.py`): a time less than 1e-8
bins below an edge counts as on the edge, where the window counts as one
bin and Δ as the bin of STTC. Rounding errors are about 1e-16 of the time,
far inside this margin.

The functions that select spikes in a window or bin them also take an
optional `dt`, the step of the grid the spike times lie on. Given `dt`,
they compare times in whole steps, which is exact; on grid data both ways
give the same results. Pass `dt` only for spike times on a grid, such as
the output of a simulation; with `dt`, times off the grid (generated,
jittered or recorded spikes) raise a `ValueError`. The measures that build
a signal from the spikes place each spike on one of its samples: the
kernel rate, χ and the synaptic-current proxy on the nearest sample, PLV
and PPC on the sample whose bin holds the spike, and the filtered-spikes
LFP proxy on the first sample at or after it.

## The network

`run_brunel(g=5.0, eta=2.0, simtime=2*second, N=12500, epsilon=0.1,
J=0.1*mV, D=1.5*ms, *, n_seed=12345, record_v=False, v_fraction=0.02,
connectivity='bernoulli')` simulates N leaky integrate-and-fire neurons
(80% excitatory) with random connectivity (probability epsilon),
transmission delay D, relative inhibition g, and external Poisson drive
eta = nu_ext / nu_thr.

- Connectivity: by default each pair is connected with probability
  epsilon, so the number of inputs varies from neuron to neuron.
  `connectivity='fixed_indegree'` gives every neuron exactly C_E = εN_E
  excitatory and C_I = εN_I inhibitory inputs, with no autapses, as in
  Brunel (2000).
- Delta synapses: each input spike makes the membrane potential jump by J
  (or −gJ).
- During the refractory period of 2 ms, v is clamped at V_r and every
  input is lost. Brian's refractory period is the half-open interval
  [0, τ_ref) after a spike, so τ_ref = 2.1 ms (2 ms + dt) gives the closed
  interval [0, 2 ms] of Brunel (2000).
- The external drive is one Poisson source per neuron at rate C_E ν_ext.
  Each source draws a Poisson number n of spikes per time step, and its
  target jumps by nJ (a `PoissonGroup` emits at most one spike per step,
  too few for η ≥ 1).
- `REGIMES` holds (g, η, D) of the four anchor regimes, all with
  D = 2 ms: `'SR'` (3.1, 0.8), `'AR'` (2.9, 2.5), `'AI'` (6.0, 1.8) and
  `'SI'` (6.8, 3.6), each well inside its region of the regime map of
  `figures/grid_gradient.py` (below). AI and SI are the runs of the
  D = 2 ms grid farthest from the borders of their regions; SR and AR were
  chosen by simulating points inside their regions.

`run_brunel` returns a dict with the Brian monitors, synapses and
parameters. `network/brian_data.py` turns it into plain arrays:
`brunel_data(result)` returns the E and I spike trains (`trains_E`,
`trains_I`), `dt` and `t_end`, the firing rate of the whole network
(`rate`, sampled every dt), the parameters (`g`, `eta`, `J` in mV, `D` in
s, `CE`, `CI`), the synapses as (pre, post) index arrays (`synapses_E`,
`synapses_I`) and, with `record_v=True`, the membrane potentials of
`v_fraction` of the cells (`t_v`, and `v_E` and `v_I` in mV).

### The (g, eta) grid

`network/grid.py` simulates the network on a 20 × 20 grid covering the
phase diagram of Brunel (2000), Fig. 2: g = 0.4, 0.8, …, 8 and
η = 0.2, 0.4, …, 4. All runs use the same synapses and initial potentials
(seed 12345) and otherwise the defaults (2 s, N = 12500). `--jobs` runs
several at a time, and `--delay 2` runs the grid with D = 2 ms, the delay
of Brunel's Fig. 2C, in `data/grid_D2/`:

```bash
micromamba run -p ./.micromamba python network/grid.py --delay 2 --jobs 4
```

Each run goes to its own file, `data/grid/g<g>_eta<eta>.npz`, with the
neuron of each spike in time order, the number of spikes in each time
step, the in-degrees and the shortest ISI of the run (checked against the
refractory period). Runs already stored are skipped, so an interrupted
grid resumes where it stopped, and `data/grid/summary.csv` lists the mean
E and I rates of every run. `load_run` turns a stored run into the plain
data of `brunel_data` (without the synapses), and `regime_run(name)`
returns an anchor regime in the same form: its stored grid run when there
is one (AI and SI), else the same simulation again.

```python
from network.grid import load_run, regime_run
data = load_run('data/grid/g5.2_eta2.0.npz')
data = regime_run('AI')
```

`figures/grid_regimes.py` computes the measures of every run of a grid:
CV2 and L_V for regularity, and the PLV of each neuron to the network
rhythm (corrected for chance with the pairwise phase consistency) and the
spectral entropy of the network rate for synchrony. They are computed once
and cached in `metrics.csv` in the grid's folder
(`--grid data/grid_D2` for D = 2 ms).

### Regimes from the maps, and the anchor regimes

`figures/grid_gradient.py` finds the regimes empirically, without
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
its most representative example; on the D = 2 ms grid these are the AI
and SI anchor regimes, and SR and AR were chosen by simulating points
inside their regions. All four (`REGIMES`) are marked on the map. Panels
E and F show how fast the maps of each axis change, and G the regimes.
The script prints the borders and the runs farthest from them. It reads
the cached `metrics.csv`; `--sigma` changes the smoothing.

```bash
micromamba run -p ./.micromamba python figures/grid_gradient.py --grid data/grid_D2
```

## Validation

`validation/` checks every measure on synthetic spike trains whose
answer is known, against established packages (Elephant, PySpike,
statsmodels, specparam, antropy, neurolib, Spynal) and against theory. See
`validation/README.md`.

## Figures

Every script in `figures/` writes its figure as PDF and PNG to
`figures/output/`.
The figures of the four regimes use the anchor regimes (`regime_run`):

| Script | Figure |
|---|---|
| `fig2_brunel_network.py` | the network, what J, −gJ and D mean, and the phase diagram of Brunel (2000), Fig. 2C |
| `fig3_regimes.py` | the four anchor regimes: raster, population rate, ISI histogram and PSD |
| `fig4_isi_measures.py` | distributions of CV, CV₂ and L_V across neurons in the four regimes |
| `fig5_correlations.py` | mean Pearson ρ and STTC of neuron pairs against the time scale Δt (0.1–5 ms) |
| `fig_perturbations_E.py`, `fig_perturbations_I.py` | sensitivity of STTC, L_V and spectral entropy to perturbations of the data, in AI and SI |
| `fig_ppc.py` | spike-to-population phase locking in SR (control), AI and SI: PSD and band around f_peak, spike-phase histograms, PPC per neuron, PPC against ISI CV |
| `fig_ppc_pairs.py` | spike-spike PPC_ij between pairs of neurons in SR, AI and SI: its distribution, against sqrt(PPC_i PPC_j), and the neurons' preferred phases |
| `fig_sttc_pairs_E.py`, `fig_sttc_pairs_I.py` | the mean STTC against the number of pairs it averages, in AI and SI |
| `fig_chi_voltage.py` | synchrony index χ of the E cells against the number N of recorded cells, from the membrane potentials and from the filtered spike trains, in AI and SI, and its limit N → ∞ (χ² is linear in 1/N) |
| `grid_gradient.py` | the maps of the measures, their borders and the anchor regimes (above) |

## References

- Brunel, N. (2000). Dynamics of sparsely connected networks of excitatory
  and inhibitory spiking neurons. *J. Comput. Neurosci.* 8, 183–208.
- Stimberg, M., Brette, R., Goodman, D. F. M. (2019). Brian 2, an intuitive
  and efficient neural simulator. *eLife* 8, e47314.
