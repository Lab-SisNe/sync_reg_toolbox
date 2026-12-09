# sync_reg_toolbox

Measures of regularity and synchrony of spiking neurons, each in a short
NumPy module whose code follows the equations outlined in the chapter *A Practical Guide to Synchrony and Regularity Measures in Spiking
Neural Networks* (see [About](#about)). Each module opens with a guide to the measure: what it captures, how to call it,
and what to watch for when interpreting it.

## Install

With Python 3.10 or later:

```bash
pip install git+https://github.com/Lab-SisNe/sync_reg_toolbox
```

This installs the measures with their two dependencies, NumPy and SciPy.
Two extras add optional packages:

- `network`: Brian 2, for the Brunel network in `sync_reg_toolbox.network`
  (see [The network](#the-network));
- `specparam`: specparam 2.0.0rc7, for the aperiodic exponent of
  `aperiodic.py` with `method='specparam'`, the default; without it, the
  exponent is the slope of a line fitted in log-log axes, with a warning.

```bash
pip install "sync_reg_toolbox[network,specparam] @ git+https://github.com/Lab-SisNe/sync_reg_toolbox"
```

## Quick start

The measures take plain arrays: a population is a list of spike-time
arrays, one per neuron, and a signal is an array sampled every dt. Each
measure is a module of `sync_reg_toolbox.measures` (see
[Measures](#measures)).

```python
import numpy as np
from sync_reg_toolbox.measures.CV2 import cv2, cv2_population
from sync_reg_toolbox.measures.STTC import sttc_pairs
from sync_reg_toolbox.measures.pop_rate import binned_rate
from sync_reg_toolbox.measures.PSD import psd
from sync_reg_toolbox.measures.spectral_entropy import spectral_entropy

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

Each module opens with a guide to its measure: what it captures, its
equation, how to call it, and what to watch for when interpreting it. To
read it, open the module or run

```python
import sync_reg_toolbox.measures.STTC
help(sync_reg_toolbox.measures.STTC)
```

## About

This toolbox is a companion piece to the chapter *A Practical Guide to
Synchrony and Regularity Measures in Spiking Neural Networks*, by Pedro R.
Pinheiro¹, Rafael F. Gigante¹, Thiago O. Bezerra² and Antonio C. Roque¹,
featured in *Lecture Notes in Computational Neuroscience – Volume 1*
(SISSA Medialab/OAPEN).

¹ Laboratory of Neural Systems (SisNe), Department of Physics, Faculty of
Philosophy, Sciences and Letters of Ribeirão Preto, University of São
Paulo, 14040-901 Ribeirão Preto, SP, Brazil\
² Center of Mathematics, Computing and Cognition, Federal University of
ABC, 09606-045, São Bernardo do Campo, SP, Brazil

The toolbox brings together measures of regularity and synchrony of
spiking neurons. The measures work on plain arrays of spike times or
signals, so they apply to simulated and recorded data alike. They cover
four levels of description: single neurons, pairs of spike trains
(including their time-resolved dissimilarity), populations, and
continuous population signals. A network of excitatory and inhibitory
neurons (Brunel 2000), simulated with [Brian 2](https://brian2.readthedocs.io),
serves as the worked example.

## Reproducing the chapter

The figures and the validation need Brian 2, Matplotlib and the packages
the validation compares against. `environment.yml` lists them with the
versions the code was run and validated with (Python 3.14), together with
a C++ compiler for Brian 2. With [micromamba](https://mamba.readthedocs.io):

```bash
git clone https://github.com/Lab-SisNe/sync_reg_toolbox
cd sync_reg_toolbox
micromamba create -p ./.micromamba -f environment.yml
micromamba run -p ./.micromamba pip install --no-deps spynal==0.1.5 neurolib==0.6.2 pyrasa==1.1.1
micromamba run -p ./.micromamba pip install -e .
```

The fourth command adds three validation references, Spynal, neurolib and
PyRASA, without their dependencies (see `validation/README.md`). The
functions used here do not need those of Spynal and neurolib; PyRASA asks
for pandas below version 3 but runs with the pandas of the environment,
which also holds its other dependencies. The fifth installs the clone in
editable mode, so that changes to the code take effect without
reinstalling. Without micromamba, `pip install -e ".[network,specparam]"
matplotlib` in any Python 3.10+ environment installs what the figures need,
at their latest versions and without the validation packages. Without a C++
compiler, Brian 2 generates NumPy code instead of C++. Run scripts inside
the environment, so that Brian 2 finds the compiler:

```bash
micromamba run -p ./.micromamba python validation/run_validation.py
```

or activate it first with `micromamba activate ./.micromamba`. Run the
scripts in `figures/` from the repository root: the grid figures
(`GRID_DIR` in `figures/settings.py`) and `fig_perturbations.py` (its cache)
find their files in `data/` by a path relative to the working directory.

## Repository layout

```
sync_reg_toolbox/             the package that pip installs
    measures/                 one module per measure (or family of measures),
                              each with its guide; plain NumPy
    helpers/                  code shared by the measures: windows and bins of
                              spike times (time_grid.py), populations of spike
                              trains (trains.py) and signal processing
                              (signals.py)
    network/run_brunel.py     the Brunel network in Brian 2, and REGIMES, its
                              four reference points (SR, AR, AI, SI)
    network/brian_data.py     the Brian 2 output of run_brunel as plain arrays
    network/grid.py           a 20 x 20 grid of runs over (g, eta), stored in
                              data/grid_D2/, and the reference simulations,
                              stored in data/reference/; see network/README.md
validation/                   every measure compared with established packages
                              and with theory; see validation/README.md
figures/                      one script per figure, and settings.py, the
                              settings they share (see Figures below); the
                              figures go to figures/output/
environment.yml               the environment, with the version of every package
pyproject.toml                package metadata for pip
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
L_V) and the Fano factor are NaN for a neuron with fewer than 20 spikes in
the window (`MIN_SPIKES` in `sync_reg_toolbox/helpers/trains.py`;
`min_spikes=` changes it per call). The modules are in
`sync_reg_toolbox/measures/`.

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
| | van Rossum distance | `van_rossum.py` | `van_rossum`, `van_rossum_pairs`, `van_rossum_shift_pairs` |
| | ISI-distance (profile and time average) | `ISI_distance.py` | `isi_profile`, `isi_distance`, `isi_distance_pairs` |
| | SPIKE-distance (profile and time average) | `SPIKE_distance.py` | `spike_profile`, `spike_distance`, `spike_distance_pairs` |
| (iii) population | Binned population rate | `pop_rate.py` | `binned_rate` |
| | Kernel-smoothed population rate (Gaussian) | `pop_rate_kernel.py` | `kernel_rate` |
| | Synchrony index χ (spikes or membrane potentials) | `synchrony_index.py` | `synchrony_index`, `synchrony_index_signals`, `synchrony_index_voltage` |
| | Kuramoto order parameter (phases interpolated between spikes) | `kuramoto.py` | `kuramoto_order`, `kuramoto_profile`, `neuron_phase` |
| | Autocovariance and oscillation period | `autocovariance.py` | `autocovariance`, `oscillation_period` |
| | Power spectral density (Welch, multitaper) | `PSD.py` | `psd`, `multitaper_psd` |
| | Dominant oscillation frequency f_peak | `PSD.py` | `peak_frequency` |
| | Spectral entropy | `spectral_entropy.py` | `spectral_entropy` |
| | Spike-to-population PLV | `PLV.py` | `plv_rate_population`, `plv_population`, `spike_phases_population` |
| | Spike-to-population pairwise phase consistency (PPC) | `PPC.py` | `ppc_population`, `ppc_population_exact`, `ppc_pairs` |
| (iv) continuous signals | LFP proxy (filtered spikes, synaptic currents, smoothed rate) | `LFP.py` | `phenomenological_lfp`, `lfp_proxy`, `lfp_rate_proxy` |
| | Coherence and cross-spectrum | `coherence.py` | `coherence`, `cross_spectrum` |
| | Continuous-signal PLV | `PLV.py` | `plv_signal_pair`, `plv_signals` |
| | Aperiodic exponent and spectral prominence | `aperiodic.py` | `aperiodic_exponent`, `aperiodic_fit`, `spectral_prominence` |

## The network

`run_brunel(g=5.0, eta=2.0, simtime=5.5*second, N=12500, epsilon=0.1,
J=0.1*mV, D=1.5*ms, *, n_seed=12345, record_v=False, v_fraction=0.02,
connectivity='bernoulli')` simulates N leaky integrate-and-fire neurons
(80% excitatory) with random connectivity (probability epsilon),
transmission delay D, relative inhibition g, and external Poisson drive
eta = nu_ext / nu_thr. It needs Brian 2 (the `network` extra), and
`brunel_data` turns its output into the plain arrays the measures take:

```python
from sync_reg_toolbox.network.run_brunel import run_brunel, REGIMES
from sync_reg_toolbox.network.brian_data import brunel_data
from sync_reg_toolbox.measures.FR import mean_firing_rate
from sync_reg_toolbox.measures.ISI_CV import isi_cv_population
from sync_reg_toolbox.measures.PLV import plv_rate_population

data = brunel_data(run_brunel(**REGIMES['AI']))  # g = 6, eta = 1.8, D = 2 ms, 5.5 s, N = 12500
trains_E, t_end = data['trains_E'], data['t_end']  # one spike-time array (s) per E neuron

rate_E = mean_firing_rate(trains_E, 0.5, t_end)    # Hz, transient dropped
cv_E = isi_cv_population(trains_E, t_start=0.5)    # one value per neuron
plv_i = plv_rate_population(data['trains_E'] + data['trains_I'], data['dt'],
                            0.5, t_end, freq_band=(80, 140))
                                   # PLV per neuron, against the rate of the others
```

The reference simulations are four runs of the network at fixed
parameters, the reference points (`REGIMES` in
`sync_reg_toolbox/network/run_brunel.py`), one typical example of each
regime of Brunel (2000): synchronous regular (SR), asynchronous regular
(AR), asynchronous irregular (AI) and synchronous irregular (SI). Every
figure that compares regimes uses these four runs, and the grid maps mark
their reference points. Each is a run of the (g, eta) grid below, well
inside its region of the regime map (see
[sync_reg_toolbox/network/README.md](sync_reg_toolbox/network/README.md)).

### The (g, eta) grid

`sync_reg_toolbox/network/grid.py` simulates the network on a 20 × 20
grid covering the phase diagram of Brunel (2000), Fig. 2: g = 0.4, 0.8, …,
8 and η = 0.2, 0.4, …, 4. All runs use the same synapses and initial
potentials (seed 12345) and otherwise the defaults (5.5 s, N = 12500), with
D = 2 ms, the delay of Brunel's Fig. 2C. `--jobs` runs several at a time:

```bash
micromamba run -p ./.micromamba python sync_reg_toolbox/network/grid.py --jobs 4
```

Each run goes to its own file, `data/grid_D2/g<g>_eta<eta>.npz`, with the
neuron of each spike in time order, the number of spikes in each time
step, the in-degrees and the shortest ISI of the run (checked against the
refractory period). Storing and loading runs and reference simulations,
the measures of the grid, the regimes found from them and the `data/`
folder (not in the repository; on Zenodo) are described in
[sync_reg_toolbox/network/README.md](sync_reg_toolbox/network/README.md).

## Validation

`validation/` checks every measure on synthetic spike trains whose
answer is known, against established packages (Elephant, PySpike,
statsmodels, specparam, antropy, neurolib, Spynal, Matplotlib, PyRASA,
NeuroDSP) and against theory. See `validation/README.md`.

## Figures

Every script in `figures/` makes one figure and writes it as SVG and PDF
to `figures/output/`. The figures share their settings through
`figures/settings.py`: the reference simulations (duration,
seed), the analysis (transient left out, Welch segment, frequency ranges,
STTC window, number of pairs, seed of the random draws) and the plot
style. Changing a value there changes it in every figure.

| Script | Figure |
|---|---|
| `fig_network.py` | the network, what J, −gJ and D mean, and the phase diagram adapted from Brunel (2000), Fig. 2C |
| `fig_regimes.py` | the four reference simulations: raster, rate, ISI histogram and PSD of the excitatory neurons |
| `fig_isi_measures.py` | distributions of CV, CV₂ and L_V across the excitatory neurons of the four regimes |
| `fig_correlations.py` | pairs of excitatory neurons against the time scale (0.1–20 ms): mean Pearson ρ against the bin width, mean STTC against the coincidence window Δ, and the van Rossum distance, normalized by that of circularly shifted trains, against its time constant τ_vR |
| `fig_sr_si_volleys.py` | the volleys of SR and SI: raster and rate, volleys shaded |
| `fig_lfp_proxy.py` | from spikes to a continuous signal in SI: raster, filtered E and I activity, LFP proxy and their PSDs |
| `fig_synchrony_index.py` | synchrony index χ of the E cells against the number N of recorded cells, from the membrane potentials and from the filtered spike trains, in AI and SI, and its limit N → ∞; it simulates AI and SI again, recording the membrane potentials, instead of reading `data/reference/` |
| `fig_coherence.py` | coherence and phase differences between two disjoint groups of excitatory neurons, in AI and SI |
| `fig_ppc.py` | spike-to-population phase locking in the four regimes: PSD and phase band, spike-phase histograms, PPC per neuron, PPC against ISI CV, and the fraction of significantly locked neurons in the data and in two surrogates (segments of the trains shifted; phases from an independent run, stored in `data/reference/independent/`) |
| `fig_perturbations.py` | sensitivity of STTC, L_V and spectral entropy to perturbations of the data (spike deletion, jitter, subsampling, window duration) and the mean STTC against the number of pairs it averages, in AI and SI, for the E and the I neurons (measures cached in `data/perturbations.npz`) |
| `fig_grid_regimes.py` | the maps of the measures over the grid, their borders and the regimes (see `sync_reg_toolbox/network/README.md`) |
| `fig_measure_space.py` | the runs of the grid in the space of mean STTC and mean ISI CV (or CV₂), by regime, colored by oscillatory power, for STTC windows of 1, 2 and 5 ms (cached in `data/grid_D2/sttc_delta.csv`); and the STTC terms P and T of the SI and AI reference simulations against the window |

The grid figures read the measures of `grid_metrics.py` (see
`sync_reg_toolbox/network/README.md`).

## Citation

If you use the toolbox, please cite the chapter and the toolbox:

- Pinheiro, P. R., Gigante, R. F., Bezerra, T. O. and Roque, A. C. ([year]).
  A Practical Guide to Synchrony and Regularity Measures in Spiking Neural
  Networks. In [editors] (Eds.), *Lecture Notes in Computational
  Neuroscience – Volume 1* (pp. [pages]). SISSA Medialab/OAPEN.
  https://doi.org/[chapter DOI]
- Pinheiro, P. R., Gigante, R. F., Bezerra, T. O. and Roque, A. C. (2026).
  *sync_reg_toolbox* (version 0.1.0) [Software]. Zenodo.
  https://doi.org/10.5281/zenodo.[record]

`CITATION.cff` holds the same references, for GitHub's "Cite this
repository".

## Licensing

The source code in this repository is licensed under the BSD 3-Clause License (see [LICENSE](LICENSE)).

Figures, documentation, and other non-code materials in this repository are licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0), unless otherwise stated. For details, see https://creativecommons.org/licenses/by/4.0/. The phase diagram in panel C of `Fig_network` is adapted from Brunel (2000), Fig. 2C, and is excluded from this license.

## Acknowledgments

This work is supported by the Brazilian National Council for Scientific and Technological Development (CNPq) through the National Institutes of Science and Technology Programs in Neural Computing (INCT NeuroComp, grant 408389/2024-9) and Innovative Research in Health Sciences (INCT PICS, grant 408417/2024-2). PRP is supported by a São Paulo Research Foundation (FAPESP) MSc scholarship (grants 2024/16557-9 and 2026/02588-5). RFG is supported by a FAPESP MSc scholarship (grant 2025/19941-7). TOB is supported by a FAPESP postdoctoral fellowship (grant 2026/00487-7). ACR is partially supported by CNPq (Research Productivity Grant 303359/2022‐6). 
