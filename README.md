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

[NEST](https://www.nest-simulator.org) is only needed for
`network/run_brunel_nest.py`:

```bash
micromamba install -p ./.micromamba -c conda-forge nest-simulator
```

Run scripts inside the environment, so that Brian 2 finds the compiler:

```bash
micromamba run -p ./.micromamba python tests/run_all.py
```

or activate it first with `micromamba activate ./.micromamba`. Run all
scripts **from the repository root**, so that `network` and `measures` can
be imported.

For Jupyter, register the environment as a kernel:

```bash
micromamba run -p ./.micromamba python -m ipykernel install --user --name sync_reg_measures
```

## Repository layout

```
network/run_brunel.py       Brunel network in Brian 2, and the four classical regimes
network/run_brunel_v2.py    same, with fixed in-degree and no autapses, as in Brunel (2000)
network/run_brunel_nest.py  the run_brunel_v2 network simulated with NEST
network/grid_nest.py        20 x 20 (g, eta) grid of NEST runs, stored in data/grid_nest/
measures/                   one module per measure (or family of measures), each with a user guide
tests/                      one test per module on synthetic data with known answers;
                            figures go to tests/output/
figures/                    scripts and notebooks for the manuscript figures
                            (fig2_brunel_network.py, fig3_regimes.py, grid_regimes.py)
```

## Quick start

```python
import numpy as np
from network.run_brunel import run_brunel, REGIMES
from measures.FR import firing_rate
from measures.ISI_CV import isi_cv
from measures.PLV import plv

result = run_brunel(**REGIMES['AI'])           # g = 5, eta = 2, 2 s, N = 12500

rate_E, rate_I = firing_rate(result, t_start=0.2)    # Hz, transient dropped
cv_E, cv_I = isi_cv(result, t_start=0.2)             # one value per neuron
plv_i = plv(result, freq_band=(80, 140), t_start=0.2)  # PLV per neuron

print(rate_E, np.nanmean(cv_E), np.nanmean(plv_i))
```

## The network

`run_brunel(g=5.0, N=12500, eta=2.0, simtime=2*second, epsilon=0.1,
J=0.1*mV, D=1.5*ms, n_seed=12345, synapse='delta', tau_syn_E=2*ms,
tau_syn_I=2*ms, record_v=False, v_fraction=0.02)` simulates N = N_E + N_I leaky integrate-and-fire neurons
(80% excitatory) with Bernoulli random connectivity (probability epsilon),
transmission delay D, inhibition g, and external Poisson drive
eta = nu_ext / nu_thr.

- `synapse='delta'` (default) is Brunel's original model: each input spike
  makes the membrane potential jump by J (or −gJ).
- `synapse='exponential'` uses current-based synapses that decay with
  `tau_syn_E` / `tau_syn_I`, normalized so that one spike has the same total
  effect on the membrane potential as in the delta model.
- `REGIMES` holds (g, eta) for the regimes of Brunel (2000), Fig. 8:
  `'SR'` (3, 2), `'SI_fast'` (6, 4), `'AI'` (5, 2), `'SI_slow'` (4.5, 0.9).

It returns a dict with the spike monitors (`spE`, `spI`), population-rate
monitors (`rateE`, `rateI`), synapses (`S_E`, `S_I`), and the parameters.
All spikes are recorded. With `record_v=True` it also returns `vE` and
`vI`: `StateMonitor`s of the membrane potential of `v_fraction` (2%) of
the E and I neurons.

`network/run_brunel_v2.py` has the same `run_brunel` and `REGIMES`, with
these differences:

- Every neuron receives exactly C_E = εN_E excitatory and C_I = εN_I
  inhibitory inputs (fixed in-degree), as in Brunel (2000).
  `run_brunel.py` connects each pair with probability ε instead, so the
  number of inputs varies from neuron to neuron, and so does the firing
  rate (37.9 ± 24.5 Hz across neurons in the AI regime, against
  37.2 ± 2.8 Hz with fixed in-degree). `connectivity='bernoulli'` keeps
  the per-pair draws.
- No neuron connects to itself.
- The default is g = 5.
- The arguments follow the order of the manuscript listing:
  `run_brunel(g, eta, simtime, N, epsilon, J, D)`. `n_seed`,
  `connectivity`, `synapse`, `tau_syn_E`, `tau_syn_I`, `dt`, `record_v`
  and `v_fraction` must be given by name.
- The time step `dt` is a parameter (0.1 ms by default).

`network/run_brunel_nest.py` simulates the same network with NEST
(`iaf_psc_delta`, or `iaf_psc_exp` for exponential synapses). It has the
same `run_brunel` signature, defaults and `REGIMES` as
`run_brunel_v2.py`, plus `n_threads` (4 by default). Its connections are
drawn with the same code, so for the same `n_seed` both simulators use
exactly the same synapses. It returns the same dict, with objects that
look like the Brian monitors and synapses, so every function in
`measures/` works on it. Spike times follow Brian's convention: NEST
stamps a spike at the end of its time step, so the times are shifted back
by `dt`. With `record_v=True`, membrane potentials are recorded by NEST
multimeters. A run is reproducible for the same `n_seed` and `n_threads`.
NEST adds input spikes before the threshold test of a time step and Brian
after it, so in Brian a spike acts one step later, as if the delay were
D + dt. Firing rates, CV and synchrony agree between the simulators, but
the fastest rhythms are a little faster in NEST (SR: 333 Hz against
312.5 Hz).

### The (g, eta) grid

`network/grid_nest.py` simulates the NEST network on a 20 × 20 grid
covering the phase diagram of Brunel (2000), Fig. 2: g = 0.4, 0.8, …, 8
and η = 0.2, 0.4, …, 4. All 400 runs use the same synapses and initial
potentials (seed 12345) and otherwise the defaults (2 s, N = 12500).
The full grid takes about 5 hours on 4 threads:

```bash
micromamba run -p ./.micromamba python network/grid_nest.py
```

`--delay 2` runs the same grid with D = 2 ms, the delay of Brunel's
Fig. 2C, in `data/grid_nest_D2/` (about 8 hours).

Each run goes to its own file, `data/grid_nest/g<g>_eta<eta>.npz`, which
holds the neuron of each spike in time order (uint16) and the number of
spikes in each time step (uint16). That is 2 bytes per spike before
compression; very regular runs compress to under 1 bit per spike.
Runs already stored are skipped, so an interrupted grid resumes where it
stopped. `data/grid_nest/summary.csv` lists the mean E and I rates of every
run. `load_run` turns a stored run back into a dict like `run_brunel`'s,
so the measures work on it:

```python
from network.grid_nest import load_run
result = load_run('data/grid_nest/g5.2_eta2.0.npz')
# synapses=True rebuilds S_E and S_I (for measures.LFP.lfp_proxy)
```

`figures/grid_regimes.py` reconstructs the regimes from the grid. It uses
the mean ISI CV for irregularity and the PLV of each neuron to the network
rhythm for synchrony, corrected for chance with the pairwise phase
consistency. The figure maps the rate, CV, PLV and regimes, with Brunel's
boundaries overlaid. The measures are computed once, in about 3 minutes,
and cached in `metrics.csv` in the grid's folder. Use `--grid data/grid_nest_D2` for the D = 2 ms
grid; its figure is `figures/Grid_regimes_D2.pdf`.

## Measures

Conventions: times are in seconds and frequencies in Hz (plain floats);
`t_start` (and `t_end`) select the observation window, e.g. to discard an
initial transient; functions named `*_monitor` work on any Brian
`SpikeMonitor` (or an object with `.i` and `.t`), `*_pair` functions on two
spike-time arrays, and the functions taking `result` on the dict returned by
`run_brunel`. Measures that are undefined for a neuron (e.g. fewer than 3
spikes) return NaN, so summarize with `np.nanmean` / `np.nanmedian`.

| Level | Measure | Module | Main functions |
|---|---|---|---|
| (i) single neuron | Firing rate (per neuron and mean) | `FR.py` | `firing_rate`, `neuron_rates_monitor`, `mean_rate_monitor` |
| | ISI distribution (per neuron or pooled) | `ISI_hist.py` | `isi_histogram`, `neuron_isis_monitor`, `pooled_isi_monitor` |
| | CV of interspike intervals | `ISI_CV.py` | `isi_cv`, `isi_cv_monitor` |
| | Local coefficient of variation CV₂ | `CV2.py` | `cv2`, `cv2_monitor` |
| | Local variation L_V | `LV.py` | `lv`, `lv_monitor` |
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
| | Autocovariance and oscillation period | `autocovariance.py` | `autocovariance`, `oscillation_period` |
| | Power spectral density (Welch, multitaper) | `PSD.py` | `psd`, `multitaper_psd` |
| | Dominant oscillation frequency f_peak | `PSD.py` | `peak_frequency` |
| | Spectral entropy | `spectral_entropy.py` | `spectral_entropy` |
| | Spike-to-population PLV | `PLV.py` | `plv`, `plv_monitor` |
| (v) continuous signals | LFP proxy (filtered spikes, synaptic currents, smoothed rate) | `LFP.py` | `phenomenological_lfp`, `lfp_proxy`, `lfp_rate_proxy` |
| | Coherence and cross-spectrum | `coherence.py` | `coherence`, `cross_spectrum` |
| | Continuous-signal PLV | `PLV.py` | `plv_signal_pair`, `plv_signals` |

The single-neuron, pairwise and time-resolved functions taking `result`
return separate values for the E and I populations; the PLV functions treat
the network as a single population.

### Not implemented yet

- (i) Fano factor F(w)

## Tests

`tests/test_<module>.py` tests the module `measures/<module>.py` on
synthetic spike trains and signals with **known answers**, without
simulating the network, checks the results with `assert`, and saves a
figure (in the style of the notebooks in `figures/`) to
`tests/output/test_<module>.png`. Run them all (about a minute):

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
| `test_ISI_hist` | gamma processes: histogram = gamma density, mean ISI = 1/ν |
| `test_ISI_CV` | gamma order k: CV = 1/√k; inflated by a rate step (exact value) |
| `test_CV2` | gamma: exact E[CV₂]; robust to a rate step |
| `test_LV` | gamma: L_V = 3/(2k+1); robust to a rate step |
| `test_pearson` | shared spike fraction c: ρ = c; with jitter, exact ρ vs bin width |
| `test_STTC` | identical trains: 1; independent: 0 at any rate; antiphase clocks: −(T_A+T_B)/2 |
| `test_cross_correlation` | brute-force pair counts; independent: ν_iν_j; delay and common-input peaks; rhythm: 1 + (m²/2) cos 2πfτ |
| `test_victor_purpura` | hand examples; q → 0 and q → ∞ limits; full dynamic-programming table |
| `test_van_rossum` | one spike: √½; two spikes: √(1 − e^(−δ/τ)); grid integral; τ limits |
| `test_spike_distances` | hand examples and PySpike values; shifted clocks: ISI 0, SPIKE = shift/period |
| `test_pop_rate` | exact counts; Poisson population: Var(r) = ν/(NΔt) |
| `test_pop_rate_kernel` | unit-area kernel; rhythm damped by e^(−(2πfh)²/2) |
| `test_synchrony_index` | identical: 1; independent: 1/√N; shared events: χ² = p + (1−p)/N; one cluster, sparse and antiphase clusters; membrane potentials: identical, independent, shared + private, time window |
| `test_autocovariance` | direct sum; Wiener–Khinchin; sine, AR(1) and AR(2) autocorrelations |
| `test_PSD` | white-noise level 2σ²dt; AR(1) spectrum; f_peak; multitaper scatter 1/√K |
| `test_spectral_entropy` | flat: 1; one bin: 0; decreases as an oscillation grows |
| `test_PLV` | arrow sums; jitter: e^(−(2πfσ)²/2); chance √(π/4M); frequency mismatch: \|sinc(ΔfT)\| |
| `test_LFP` | single-spike kernel; unit area; low-pass 1/√(1+(2πfτ)²); exact synaptic currents of a toy network |
| `test_coherence` | SciPy; shared signal: 1/4; delayed copy: 1 and phase −2πfd; bias 1/K; coherence vs PLV with independent amplitudes |

`tests/helpers.py` holds the synthetic data generators, objects that mimic
the Brian monitors and the `run_brunel` result, and the plot style.
`test_spike_distances.py` also compares with
[PySpike](https://github.com/mariomulansky/PySpike) when it is installed
(optional). `tests/lfp_proxy.py` is not a test: it simulates the four
regimes of the network and plots the LFP proxy of each.

## References

- Brunel, N. (2000). Dynamics of sparsely connected networks of excitatory
  and inhibitory spiking neurons. *J. Comput. Neurosci.* 8, 183–208.
- Stimberg, M., Brette, R., Goodman, D. F. M. (2019). Brian 2, an intuitive
  and efficient neural simulator. *eLife* 8, e47314.
