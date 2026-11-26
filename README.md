# sync_reg_measures

Python implementations of measures of **regularity** and **synchrony** in
spiking neural networks, applied to the sparsely connected excitatory–
inhibitory network of Brunel (2000) simulated with
[Brian 2](https://brian2.readthedocs.io).

The measures follow a hierarchy of five levels of description: single
neurons, pairs of spike trains, time-resolved spike-train dissimilarity,
population and cross-level activity, and continuous population signals.
Every module in `measures/` starts with a short **user guide** (the metric,
its equation, the functions, an example and the pitfalls): open the file or
run `help(measures.<module>)`.

## Setup

The code needs Python 3.12 with Brian 2, NumPy, SciPy and Matplotlib. A C++
compiler is optional but makes Brian 2 much faster (without one it falls
back to slower NumPy code generation).

With [micromamba](https://mamba.readthedocs.io) (no root access needed),
from the repository root:

```bash
micromamba create -p ./.micromamba -c conda-forge python=3.12 brian2 numpy scipy matplotlib ipykernel cxx-compiler
```

Then install the repository into the environment in editable mode, so that
`measures`, `network` and `time_grid` can be imported from any script or
notebook, wherever it is (changes to the code take effect without
reinstalling):

```bash
micromamba run -p ./.micromamba pip install -e .
```

Import the measures through the package (`from measures.STTC import sttc`).

Run scripts inside the environment, so that Brian 2 finds the compiler:

```bash
micromamba run -p ./.micromamba python tests/run_all.py
```

or activate it first with `micromamba activate ./.micromamba`. Run
`figures/grid_regimes.py` and `figures/grid_gradient.py` **from the
repository root**, since they read the grid from `data/grid/` by a relative
path.

For Jupyter, register the environment as a kernel:

```bash
micromamba run -p ./.micromamba python -m ipykernel install --user --name sync_reg_measures
```

## Repository layout

```
network/run_brunel.py       Brunel network in Brian 2, and REGIMES, the four anchor
                            regimes (SR, AR, AI, SI)
network/grid.py             20 x 20 (g, eta) grid of runs, stored in data/grid/
measures/                   one module per measure (or family of measures), each with a user guide
pyproject.toml              package metadata for pip install -e .
time_grid.py                helpers for spike times on the simulation grid (windows and
                            bins in whole steps), used by measures/
tests/                      one test per module on synthetic data with known answers;
                            figures go to tests/output/
validation/                 one pipeline comparing every measure with Elephant,
                            PySpike and other references, and with theory
                            (validation matrix); see validation/README.md
figures/                    one script per manuscript figure (see Figures below);
                            the figures (PDF, PNG) go to figures/output/
```

## Quick start

```python
import numpy as np
from network.run_brunel import run_brunel, REGIMES
from measures.FR import firing_rate
from measures.ISI_CV import isi_cv
from measures.PLV import plv

result = run_brunel(**REGIMES['AI'])   # g = 6, eta = 1.8, D = 2 ms, 2 s, N = 12500

rate_E, rate_I = firing_rate(result, t_start=0.2)    # Hz, transient dropped
cv_E, cv_I = isi_cv(result, t_start=0.2)             # one value per neuron
plv_i = plv(result, freq_band=(80, 140), t_start=0.2)  # PLV per neuron

print(rate_E, np.nanmean(cv_E), np.nanmean(plv_i))
```

## The network

`run_brunel(g=5.0, eta=2.0, simtime=2*second, N=12500, epsilon=0.1,
J=0.1*mV, D=1.5*ms, *, n_seed=12345, record_v=False, v_fraction=0.02,
connectivity='bernoulli')`
simulates N = N_E + N_I leaky integrate-and-fire neurons (80% excitatory)
with Bernoulli random connectivity (probability epsilon), transmission
delay D, inhibition g, and external Poisson drive eta = nu_ext / nu_thr.

- Connectivity: by default each pair is connected with probability epsilon,
  so the number of inputs varies from neuron to neuron.
  `connectivity='fixed_indegree'` gives every neuron exactly C_E = εN_E
  excitatory and C_I = εN_I inhibitory inputs, with no autapses, as in
  Brunel (2000).

- Delta synapses, Brunel's original model: each input spike makes the
  membrane potential jump by J (or −gJ).
- During the refractory period (2 ms) v is clamped at V_r and every input,
  recurrent or external, is lost (`v_post += J*int(not_refractory_post)`).
  Brian's refractory period is the half-open interval [0, τ_ref) after the
  spike, so `tau_ref` = 2.1 ms (2 ms + dt) is used: it closes the
  interval at 2 ms, as in Brunel (2000) and NEST. With 2 ms, an input
  arriving exactly D = 2 ms after a spike would be kept, and the SR regime
  would lock into one volley every D + dt.
- The external drive is one Poisson source per neuron at rate C_E·ν_ext,
  connected one-to-one. A `PoissonGroup` cannot be used: it emits at most
  one spike per time step, and C_E·ν_ext·dt = η, so for η ≥ 1 it would fire
  at every step (a regular 10 kHz drive). Each source draws instead a
  Poisson number n of spikes per step, and its target jumps by nJ
  (validated by `figures/fig_external_input.py`).
- `REGIMES` holds (g, η, D) of the four anchor regimes of the manuscript,
  all with D = 2 ms: `'SR'` (1.6, 1.4), `'AR'` (4.0, 3.4), `'AI'`
  (6.0, 1.8) and `'SI'` (6.8, 3.6). Each is the run of the D = 2 ms grid
  farthest from the borders of its region on the maps of
  `figures/grid_gradient.py` (below). The earlier NEST network (fixed
  in-degree, inputs not blocked while refractory) had (1.6, 1.8),
  (4.0, 3.4), (6.4, 2.0) and (6.8, 3.4); all four fall in the same regime
  on the grid of this one.

It returns a dict with the spike monitors (`spE`, `spI`), population-rate
monitors (`rateE`, `rateI`), synapses (`S_E`, `S_I`), and the parameters.
All spikes are recorded. With `record_v=True` it also returns `vE` and
`vI`: `StateMonitor`s of the membrane potential of `v_fraction` (2%) of
the E and I neurons.

### The (g, eta) grid

`network/grid.py` simulates the network on a 20 × 20 grid covering the
phase diagram of Brunel (2000), Fig. 2: g = 0.4, 0.8, …, 8 and
η = 0.2, 0.4, …, 4. All 400 runs use the same synapses and initial
potentials (seed 12345) and otherwise the defaults (2 s, N = 12500).
A run takes 30 s (AI) to 100 s (SR, ~10⁷ spikes) and about 1.5 GB;
`--jobs` runs several at a time:

```bash
micromamba run -p ./.micromamba python network/grid.py --jobs 4
```

`--delay 2` runs the same grid with D = 2 ms, the delay of Brunel's
Fig. 2C, in `data/grid_D2/`; the anchor regimes (`REGIMES`) are found on
it.

Each run goes to its own file, `data/grid/g<g>_eta<eta>.npz`, which
holds the neuron of each spike in time order (uint16) and the number of
spikes in each time step (uint16), plus the in-degrees and the shortest ISI
of the run (checked against the refractory period). That is 2 bytes per
spike before compression; very regular runs compress to under 1 bit per
spike. Runs already stored are skipped, so an interrupted grid resumes
where it stopped. `data/grid/summary.csv` lists the mean E and I rates of
every run. `load_run` turns a stored run back into a dict like
`run_brunel`'s (without the synapses), so the measures work on it:

```python
from network.grid import load_run, regime_run
result = load_run('data/grid/g5.2_eta2.0.npz')
result = regime_run('AI')   # an anchor regime: its stored run of the D = 2 ms grid
```

`regime_run(name)` returns the run of an anchor regime: the stored grid
run when it is there, else the same simulation again (same seed, same
spikes).

`figures/grid_regimes.py` computes the measures of every run of a grid:
CV2 and L_V for regularity, and the PLV of each neuron to the network
rhythm (corrected for chance with the pairwise phase consistency) and the
spectral entropy of the network rate for synchrony. They are computed once,
in about 3 minutes, and cached in `metrics.csv` in the grid's folder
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
its most representative example; on the D = 2 ms grid these are the four
anchor regimes (`REGIMES`), marked on the map. Panels E and F show how
fast the maps of each axis change, and G the regimes. The script prints
the borders and the runs farthest from them. It reads the cached `metrics.csv`; `--sigma` changes the
smoothing.

```bash
micromamba run -p ./.micromamba python figures/grid_gradient.py --grid data/grid_D2
```

## Figures

Every script in `figures/` writes its figure as PDF and PNG to
`figures/output/`.
The figures of the four regimes use the anchor regimes, each from its run
of the D = 2 ms grid (`regime_run`):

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


## Measures

Conventions: times are in seconds and frequencies in Hz (plain floats);
`t_start` (and `t_end`) select the observation window, e.g. to discard an
initial transient; functions named `*_monitor` work on any Brian
`SpikeMonitor` (or an object with `.i` and `.t`), `*_pair` functions on two
spike-time arrays, and the functions taking `result` on the dict returned by
`run_brunel`. Measures that are undefined for a neuron (e.g. fewer than 3
spikes) return NaN, so summarize with `np.nanmean` / `np.nanmedian`.

Spike times from a simulation lie on a grid of step dt (0.1 ms in
`run_brunel`). Spikes then often fall exactly on the edge of the window
[t_start, t_end) or of a bin, pairs of spikes are often exactly a window Δ
apart, and ISIs often equal a whole number of bins.  The measures settle
them by their definition:

- a spike exactly on t_start is in the window, one exactly on t_end is
  not;
- binned measures put a spike on a bin edge in the bin that starts there
  (they round (time / bin width) before taking its floor, or add a margin
  of 1e-8 bins);
- STTC counts spikes exactly Δ apart as coincident;
- the ISI histogram puts an ISI on an edge in the bin that starts there.

Every function that selects spikes in [t_start, t_end) or bins spike
times also takes an optional `dt`, the step of the grid: `FR`, `ISI_hist`,
`ISI_CV`, `CV2`, `LV`, `FF`, `cross_correlation`, `pearson`, `STTC`,
`victor_purpura`, `van_rossum`, `spike_distances` and `pop_rate`. Given
`dt`, they compare times in whole steps (helpers in `time_grid.py`), which
is exact. Without it, they compare floats (with the margins above). For
dt = 0.1 ms both give the same results on grid data. With other steps, or
edges computed by arithmetic, a spike exactly on a window edge can fall on
the wrong side of a float comparison (see `time_grid.py`); `dt` avoids it.
`pop_rate_kernel`, `synchrony_index`, `PLV` and `LFP` place spikes on the
samples of the signals they compute, so they work in steps already.
`kuramoto` uses every spike, inside the window or not (a phase needs a
spike on each side), and only samples its order parameter at the steps
of the window, so no spike is ever on a window edge.

Pass `dt` only when the spike times lie on the grid: the output of a
simulation, as recorded. Leave it out for spike times that are not on a
grid: continuous times (e.g. generated Poisson trains), recorded data, and
simulated spikes moved off the grid, such as the jittered spikes of
`fig_perturbations_E/I`. With `dt`, such times raise a `ValueError`, so
the mistake cannot go unnoticed; without it, the measures work on any
spike times.

| Level | Measure | Module | Main functions |
|---|---|---|---|
| (i) single neuron | Firing rate (per neuron and mean) | `FR.py` | `firing_rate`, `neuron_rates_monitor`, `mean_rate_monitor` |
| | ISI distribution (per neuron or pooled) | `ISI_hist.py` | `isi_histogram`, `neuron_isis_monitor`, `pooled_isi_monitor` |
| | CV of interspike intervals | `ISI_CV.py` | `isi_cv`, `isi_cv_monitor` |
| | Local coefficient of variation CV₂ | `CV2.py` | `cv2`, `cv2_monitor` |
| | Local variation L_V | `LV.py` | `lv`, `lv_monitor` |
| | Fano factor of spike counts F(w) | `FF.py` | `fano_factor`, `fano_factor_monitor` |
| (ii) pairwise | Cross-correlogram R_ij(τ) | `cross_correlation.py` | `cross_correlogram`, `cross_correlogram_monitor`, `cross_correlogram_pair` |
| | Binned Pearson correlation | `pearson.py` | `pearson`, `pearson_monitor`, `pearson_pair` |
| | Spike-time tiling coefficient | `STTC.py` | `sttc`, `sttc_monitor`, `sttc_pair` |
| | Victor–Purpura distance | `victor_purpura.py` | `victor_purpura`, `victor_purpura_monitor`, `victor_purpura_pair` |
| | van Rossum distance | `van_rossum.py` | `van_rossum`, `van_rossum_monitor`, `van_rossum_pair` |
| (iii) time-resolved | ISI-distance (profile and time average) | `spike_distances.py` | `isi_distance`, `isi_distance_pair`, `isi_profile` |
| | SPIKE-distance (profile and time average) | `spike_distances.py` | `spike_distance`, `spike_distance_pair`, `spike_profile` |
| (iv) population / cross-level | Binned population rate | `pop_rate.py` | `binned_rate`, `binned_rate_monitor` |
| | Kernel-smoothed population rate (Gaussian) | `pop_rate_kernel.py` | `kernel_rate`, `kernel_rate_monitor` |
| | Synchrony index χ (spikes or membrane potentials) | `synchrony_index.py` | `synchrony_index`, `synchrony_index_monitor`, `synchrony_index_signals`, `synchrony_index_voltage`, `synchrony_index_voltage_monitor` |
| | Kuramoto order parameter (phases interpolated between spikes) | `kuramoto.py` | `kuramoto_order`, `kuramoto_order_monitor`, `kuramoto_profile_monitor`, `spike_phase` |
| | Autocovariance and oscillation period | `autocovariance.py` | `autocovariance`, `oscillation_period` |
| | Power spectral density (Welch, multitaper) | `PSD.py` | `psd`, `multitaper_psd` |
| | Dominant oscillation frequency f_peak | `PSD.py` | `peak_frequency` |
| | Spectral entropy | `spectral_entropy.py` | `spectral_entropy` |
| | Spike-to-population PLV | `PLV.py` | `plv`, `plv_monitor` |
| | Spike-to-population pairwise phase consistency (PPC, own spikes left out of r(t)) | `PPC.py` | `ppc`, `ppc_monitor`, `network_spike_phases`, `ppc_pairs`, `ppc_pairs_monitor` |
| (v) continuous signals | LFP proxy (filtered spikes, synaptic currents, smoothed rate) | `LFP.py` | `phenomenological_lfp`, `lfp_proxy`, `lfp_rate_proxy` |
| | Coherence and cross-spectrum | `coherence.py` | `coherence`, `cross_spectrum` |
| | Continuous-signal PLV | `PLV.py` | `plv_signal_pair`, `plv_signals` |

The single-neuron, pairwise and time-resolved functions taking `result`
return separate values for the E and I populations; the PLV and PPC
functions treat the network as a single population.

## Tests

`tests/test_<module>.py` tests the module `measures/<module>.py` on
synthetic spike trains and signals with **known answers**, without
simulating the network, checks the results with `assert`, and saves a
figure (in the style of the scripts in `figures/`) to
`tests/output/test_<module>.png`. `tests/test_time_grid.py` tests
`time_grid.py` and saves no figure: its checks are all exact. Run them all
(about a minute):

```bash
micromamba run -p ./.micromamba python tests/run_all.py
```

or one of them:

```bash
micromamba run -p ./.micromamba python tests/test_synchrony_index.py
```

| Test | Known answers checked |
|---|---|
| `test_FR` | exact counts; Poisson estimates scatter by √(ν/T) |
| `test_ISI_hist` | gamma processes: histogram = gamma density, mean ISI = 1/ν; ISIs exactly on a bin edge on the 0.1 ms grid are in the upper bin |
| `test_ISI_CV` | gamma order k: CV = 1/√k; inflated by a rate step (exact value) |
| `test_CV2` | gamma: exact E[CV₂]; robust to a rate step |
| `test_LV` | gamma: L_V = 3/(2k+1); robust to a rate step |
| `test_FF` | hand example; spikes on a window edge (0.1 ms grid) in the window that starts there; Poisson: F = 1 at any w; gamma order k: F → 1/k |
| `test_pearson` | shared spike fraction c: ρ = c; with jitter, exact ρ vs bin width; a window of exactly n bins keeps all n; spikes on a bin edge (0.1 ms grid) in the upper bin |
| `test_STTC` | identical trains: 1; independent: 0 at any rate; antiphase clocks: −(T_A+T_B)/2; spikes exactly Δ apart on the 0.1 ms grid coincide, one step more apart do not |
| `test_cross_correlation` | brute-force pair counts; lags on a bin edge (0.1 ms grid) in the upper bin; independent: ν_iν_j; delay and common-input peaks; rhythm: 1 + (m²/2) cos 2πfτ |
| `test_victor_purpura` | hand examples; q → 0 and q → ∞ limits; full dynamic-programming table |
| `test_van_rossum` | one spike: √½; two spikes: √(1 − e^(−δ/τ)); grid integral; τ limits |
| `test_spike_distances` | hand examples and PySpike values; shifted clocks: ISI 0, SPIKE = shift/period |
| `test_pop_rate` | exact counts; a window of exactly n bins keeps all n; spikes on a bin edge (0.1 ms grid) in the upper bin; Poisson population: Var(r) = ν/(NΔt) |
| `test_pop_rate_kernel` | unit-area kernel; rhythm damped by e^(−(2πfh)²/2) |
| `test_synchrony_index` | identical: 1; independent: 1/√N; shared events: χ² = p + (1−p)/N; one cluster, sparse and antiphase clusters; membrane potentials: identical, independent, shared + private, time window |
| `test_kuramoto` | phases and ρ(t) by hand; identical: 1; antiphase groups: 0; independent: √(π/4N); jittered periodic copies; sparse synchrony R(p) (exact series); ρ(t) inflated near the ends of a recording |
| `test_autocovariance` | direct sum; Wiener–Khinchin; sine, AR(1) and AR(2) autocorrelations |
| `test_PSD` | white-noise level 2σ²dt; AR(1) spectrum; f_peak; multitaper scatter 1/√K |
| `test_spectral_entropy` | flat: 1; one bin: 0; decreases as an oscillation grows |
| `test_PLV` | arrow sums; jitter: e^(−(2πfσ)²/2); chance √(π/4M); frequency mismatch: \|sinc(ΔfT)\| |
| `test_LFP` | single-spike kernel; unit area; low-pass 1/√(1+(2πfτ)²); exact synaptic currents of a toy network |
| `test_coherence` | SciPy; shared signal: 1/4; delayed copy: 1 and phase −2πfd; bias 1/K; coherence vs PLV with independent amplitudes |
| `test_time_grid` | whole steps; spikes exactly on t_start kept and on t_end left out, on grids of 0.1 and 0.3 ms (where the float comparison fails); bins in whole steps |

`tests/helpers.py` holds the synthetic data generators, objects that mimic
the Brian monitors and the `run_brunel` result, and the plot style.
`test_spike_distances.py` also compares with
[PySpike](https://github.com/mariomulansky/PySpike) when it is installed
(optional). `tests/lfp_proxy.py` is not a test: it simulates the four
anchor regimes of the network and plots the LFP proxy of each.

## Validation

`validation/run_validation.py` checks every measure in a single pipeline,
on five synthetic populations with known answers (independent Poisson,
identical copies, jittered copies, antiphase clocks and a 140 Hz rhythm).
For each measure, our value is shown next to the value of a reference
implementation on the same input (Elephant, PySpike, statsmodels, antropy,
specparam, neurolib or Spynal) and next to its analytical value. The
synchrony index χ and the synaptic-current LFP proxy have no reference
implementation.

It writes the validation matrix, a figure of example curves (PSD, spike
phases, coherence) and a CSV to `validation/output/`, in
3 to 5 minutes. It needs Elephant, PySpike, specparam, statsmodels,
antropy, neurolib and Spynal (the last two installed with `--no-deps`,
see `validation/README.md`), which explains the method and lists the
differences found.

```bash
micromamba run -p ./.micromamba python validation/run_validation.py
```

## References

- Brunel, N. (2000). Dynamics of sparsely connected networks of excitatory
  and inhibitory spiking neurons. *J. Comput. Neurosci.* 8, 183–208.
- Stimberg, M., Brette, R., Goodman, D. F. M. (2019). Brian 2, an intuitive
  and efficient neural simulator. *eLife* 8, e47314.
